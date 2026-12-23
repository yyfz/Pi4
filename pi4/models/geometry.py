"""Differentiable geometry path and geometry-only safetensors exports."""

from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .decoder import GeometryDecoder
from .encoder import Encoder
from .heads import CameraHead, MetricHead, PointHead
from .layers import patch_positions


def checkpoint_path(source):
    path = Path(source)
    if path.is_file():
        return path
    if path.is_dir():
        return path / "model.safetensors"
    if path.suffix or path.is_absolute():
        raise FileNotFoundError(path)
    from huggingface_hub import hf_hub_download

    return hf_hub_download(str(source), "model.safetensors")


class MatchingHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(1024)
        self.query = nn.Linear(1024, 1024)
        self.key = nn.Linear(1024, 1024)
        self.register_buffer("temperature", torch.tensor(0.1))

    def forward(self, patches, edges):
        b = edges.shape[0]
        features = self.norm(patches.float().reshape(b, -1, *patches.shape[1:]))
        batch = torch.arange(b, device=edges.device)[:, None]
        query = F.normalize(self.query(features), dim=-1, eps=1e-6)
        key = F.normalize(self.key(features), dim=-1, eps=1e-6)
        q, k = query[batch, edges[..., 0]], key[batch, edges[..., 1]]
        return (q @ k.transpose(-2, -1)) / self.temperature.clamp_min(1e-4)


class Pi4Geometry(nn.Module):
    """Trainable modules. Use from_pretrained or initialize the backbone from DINOv3."""

    def __init__(self, *, refiner=False, metric=False, matching=False):
        super().__init__()
        self.encoder = Encoder()
        self.geometry_decoder = GeometryDecoder()
        self.point_head = PointHead(confidence=False)
        self.camera_head = CameraHead()
        self.matching = MatchingHead() if matching else None
        self.metric_head = MetricHead() if metric else None
        self.depth_refiner = None
        if refiner:
            from .refiner import DepthRefiner

            self.depth_refiner = DepthRefiner()

    @classmethod
    def from_pretrained(
        cls, source="yyfz233/Pi4", *, refiner=None, metric=None, heads_from=None, matching_path=None
    ):
        """Load geometry weights and optionally a separate training-only matching head."""
        path = checkpoint_path(source)
        extra = checkpoint_path(heads_from) if heads_from else path
        with safe_open(extra, framework="pt") as reader:
            keys = set(reader.keys())
        if metric is None:
            metric = any(k.startswith("metric_head.") for k in keys)
        if refiner is None:
            refiner = any(k.startswith("depth_refiner.") for k in keys)
        for enabled, name in ((metric, "metric_head"), (refiner, "depth_refiner")):
            if enabled and not any(k.startswith(name + ".") for k in keys):
                raise ValueError(f"Missing {name} in {extra}. Disable it or supply --heads-from.")
        with torch.device("meta"):
            model = cls(refiner=refiner, metric=metric, matching=matching_path is not None)
        groups = {"metric_head", "depth_refiner"}
        sources = {
            name: extra if name in groups else path
            for name, _ in model.named_children()
            if name != "matching"
        }
        state = {}
        if matching_path is not None:
            state.update({f"matching.{k}": v for k, v in load_file(matching_path).items()})
        for file in set(sources.values()):
            selected = tuple(k + "." for k, v in sources.items() if v == file)
            with safe_open(file, framework="pt") as reader:
                tensor_names = reader.keys()
                for key in tensor_names:
                    if key.startswith(selected) and not key.startswith("point_head.confidence."):
                        state[key] = reader.get_tensor(key)
        model.load_state_dict(state, strict=True, assign=True)
        return model.eval()

    def enable_loopmap(self, weights=None):
        """Freeze Pi4 and attach a fresh or saved LoopMap-style adapter."""
        from .loopmap import LoopMapAdapter

        adapter = LoopMapAdapter()
        if weights is not None:
            adapter.load_state_dict(load_file(weights))
        self.requires_grad_(False)
        self.geometry_decoder.adapter = adapter.to(self.geometry_decoder.register_tokens.device)
        return self.eval()

    def forward(self, images, *, steps=16, outer_steps=1, edges=None, refine=None, checkpointing=False):
        b, v, c, h, w = images.shape
        if c != 3 or h % 16 or w % 16 or steps < 2:
            raise ValueError("Use RGB, multiples of 16 for H and W, and at least two steps")
        images = images.float()
        mean = images.new_tensor([0.485, 0.456, 0.406]).view(1, 1, 3, 1, 1)
        std = images.new_tensor([0.229, 0.224, 0.225]).view(1, 1, 3, 1, 1)
        positions = patch_positions(b * v, h // 16, w // 16, images.device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=images.is_cuda):
            tokens = self.encoder(
                ((images - mean) / std).flatten(0, 1), augment=self.training, checkpointing=checkpointing
            )
            geometry, _ = self.geometry_decoder(
                tokens, positions, b, v, steps=steps, outer_steps=outer_steps, checkpointing=checkpointing
            )
        patches = geometry[:, 5:]

        def run(module, *args, **kwargs):
            if checkpointing:
                return checkpoint(module, *args, use_reentrant=False, **kwargs)
            return module(*args, **kwargs)

        out = {}
        if v > 1 or not self.training:
            out["camera_poses"] = run(self.camera_head, geometry, positions).reshape(b, v, 4, 4)
        if v > 1 and self.matching is not None and edges is not None:
            out["match_logits"] = run(self.matching, patches, edges)
        if self.metric_head is not None:
            out["log_metric"] = run(self.metric_head, patches, positions[:, 5:], b, return_log=True)
            out["metric_scale"] = out["log_metric"].exp()

        # Dense heads operate independently per image. Bound memory for long clips.
        chunk = 4 if self.training else 1
        decoded = [run(self.point_head, x, h, w) for x in patches.split(chunk)]
        rays, log_z = [torch.cat([frame[i] for frame in decoded]) for i in (0, 1)]
        out["rays"] = rays.view(b, v, h, w, 2)
        direction = F.pad(rays, (0, 1), value=1)
        coarse = direction * log_z.exp()[..., None]
        out["coarse_local_points"] = coarse.view(b, v, h, w, 3)
        out["local_points"] = out["coarse_local_points"]
        if self.depth_refiner is not None:
            if refine is None:
                refine = torch.ones(b, device=images.device, dtype=torch.bool)
            active = refine.repeat_interleave(v)
            if not self.training:
                # Preserve the original single-frame feature strides for sparse inference.
                points = [
                    self.depth_refiner(x, z.exp().clamp_min(1e-6).log(), f) if use else p
                    for (x, z, _, f), use, p in zip(decoded, active.tolist(), coarse.split(1))
                ]
                out["local_points"] = torch.cat(points).view(b, v, h, w, 3)
            elif not active.any():
                out["log_depths"] = []
            else:
                depth = log_z.exp().clamp_min(1e-6).log()
                feature = torch.cat([frame[3] for frame in decoded])
                chunks = [
                    self.depth_refiner(x, z, f, return_steps=True, checkpointing=checkpointing)
                    for x, z, f in zip(
                        rays[active].split(chunk), depth[active].split(chunk), feature[active].split(chunk)
                    )
                ]
                rounds = [torch.cat(parts) for parts in zip(*chunks)]
                out["log_depths"] = [z.view(-1, v, h, w) for z in rounds]
                points = coarse.clone()
                points[active] = direction[active] * rounds[-1].exp()[..., None]
                out["local_points"] = points.view(b, v, h, w, 3)
        return out
