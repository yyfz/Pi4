"""Small trainable updates for repeated passes through the geometry decoder."""

import torch
from torch import nn


def lora_branch(rank):
    down = nn.Linear(1024, rank, bias=False)
    up = nn.Linear(rank, 1024, bias=False)
    nn.init.zeros_(up.weight)
    return nn.Sequential(down, up)


class AttentionLoRA(nn.Module):
    """Independent rank-64 updates to Q, K, V and O."""

    def __init__(self):
        super().__init__()
        rank, alpha = 64, 128
        self.scale = alpha / rank
        self.q = lora_branch(rank)
        self.k = lora_branch(rank)
        self.v = lora_branch(rank)
        self.o = lora_branch(rank)

    def qkv(self, x):
        return self.scale * torch.cat((self.q(x), self.k(x), self.v(x)), dim=-1)

    def proj(self, x):
        return self.scale * self.o(x)


class LoopMapAdapter(nn.Module):
    def __init__(self):
        super().__init__()
        self.frame_attn = AttentionLoRA()
        self.global_attn = AttentionLoRA()
        self.fusion = nn.Linear(2048, 1024)
        nn.init.zeros_(self.fusion.weight)
        nn.init.zeros_(self.fusion.bias)

    def fuse(self, initial, previous):
        delta = self.fusion(torch.cat((initial, previous.detach()), dim=-1))
        return initial + delta.to(initial.dtype)
