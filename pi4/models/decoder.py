import math

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from .layers import Block


class TimeGates(nn.Module):
    def __init__(self, steps):
        super().__init__()
        self.register_buffer("encoding", torch.empty(steps, 128))
        self.proj = nn.Sequential(nn.Linear(128, 64), nn.SiLU(), nn.Linear(64, 3072))

    @staticmethod
    def intervals(steps, device):
        freq = torch.exp(-math.log(10000.0) * torch.arange(32, device=device).float() / 32)
        times = torch.arange(steps + 1, device=device).float() / (steps - 1)
        phase = times.clamp_max(1)[:, None] * freq
        embeddings = torch.cat((phase.cos(), phase.sin()), -1)
        return torch.cat((embeddings[:-1], embeddings[1:]), -1)

    def forward(self, step, batch_size, intervals=None):
        table = self.encoding if intervals is None else intervals
        encoding = table[step].expand(batch_size, -1).contiguous()
        gates = self.proj(encoding) + 1
        return gates.reshape(batch_size, 3, 1024).permute(1, 0, 2).unsqueeze(2)


class GeometryDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_tokens = nn.Parameter(torch.empty(1, 1, 5, 1024))
        self.frame_block = Block(1024, 16, normalize=True, scaled=True)
        self.global_block = Block(1024, 16, normalize=True, scaled=True)
        self.readout = Block(1024, 16, normalize=True, scaled=True)
        self.frame_gates = TimeGates(16)
        self.global_gates = TimeGates(16)
        self.adapter = None

    def forward(self, tokens, positions, batch_size, frames, *, steps=16, outer_steps=1, checkpointing=False):
        if outer_steps < 1 or (outer_steps > 1 and self.adapter is None):
            raise ValueError("Use positive outer_steps and call enable_loopmap() for multiple passes")
        initial = torch.cat(
            (
                self.register_tokens.expand(batch_size, frames, -1, -1).reshape(
                    batch_size * frames, 5, 1024
                ),
                tokens,
            ),
            dim=1,
        )
        token_count = initial.shape[1]
        intervals = None if steps == 16 else TimeGates.intervals(steps, tokens.device)

        def apply(block, x, **kwargs):
            if checkpointing and torch.is_grad_enabled():
                return checkpoint(block, x, use_reentrant=False, **kwargs)
            return block(x, **kwargs)

        def recurrent(features):
            for index in range(steps):
                features = apply(
                    self.frame_block,
                    features.reshape_as(initial),
                    positions=positions,
                    gates=self.frame_gates(index, batch_size * frames, intervals),
                    lora=self.adapter.frame_attn if self.adapter is not None else None,
                )
                features = apply(
                    self.global_block,
                    features.reshape(batch_size, frames * token_count, 1024),
                    gates=self.global_gates(index, batch_size, intervals),
                    lora=self.adapter.global_attn if self.adapter is not None else None,
                )
            return features.reshape_as(initial)

        features = initial
        if outer_steps > 1:
            # Never reuse a no-grad cast of trainable weights in the final pass.
            device = tokens.device.type
            with torch.no_grad(), torch.autocast(
                device, enabled=torch.is_autocast_enabled(device), cache_enabled=False
            ):
                features = recurrent(initial)
                for _ in range(outer_steps - 2):
                    features = recurrent(self.adapter.fuse(initial, features))
            features = self.adapter.fuse(initial, features)
        features = apply(self.readout, recurrent(features), positions=positions)
        return features, initial


class SpatialCondition(nn.Module):
    def __init__(self):
        super().__init__()
        self.geometry = nn.Sequential(nn.LayerNorm(1024), nn.Linear(1024, 256))
        self.time = nn.Linear(64, 256)
        self.output = nn.Sequential(nn.SiLU(), nn.Linear(256, 4096))
        self.register_buffer("time_encoding", torch.empty(8, 64))

    def forward(self, geometry, step):
        encoding = self.time_encoding[step].expand(geometry.shape[0], -1).contiguous()
        return self.output(
            self.geometry(geometry.float()) + self.time(encoding)[:, None]
        ).chunk(4, dim=-1)


class MotionDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.frame_block = Block(1024, 16, normalize=True, scaled=True)
        self.global_block = Block(1024, 16, normalize=True, scaled=True)
        self.readout = Block(1024, 16, normalize=True, scaled=True)
        self.frame_condition = SpatialCondition()
        self.global_condition = SpatialCondition()
        self.frame_gates = TimeGates(8)
        self.global_gates = TimeGates(8)

    def forward(self, initial, geometry, positions, batch_size, frames):
        token_count = initial.shape[1]
        features = initial
        for index in range(8):
            frame_geometry = geometry.reshape(batch_size * frames, token_count, 1024)
            features = self.frame_block(
                features.reshape_as(frame_geometry),
                positions,
                gates=self.frame_gates(index, batch_size * frames),
                modulation=self.frame_condition(frame_geometry, index),
            )
            global_geometry = geometry.reshape(batch_size, frames * token_count, 1024)
            features = self.global_block(
                features.reshape_as(global_geometry),
                gates=self.global_gates(index, batch_size),
                modulation=self.global_condition(global_geometry, index),
            )
        return self.readout(
            features.reshape(batch_size * frames, token_count, 1024), positions
        ).float()
