"""Pose supervision for the LoopMap-style post-training example."""

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset

from .data.mixed import load_view
from .data.tartanair import get_frame
from .data.view_sampling import load_overlap, select_scene
from .geometry import inverse


class TrajectoryClips(Dataset):
    """Use ordered TartanAir clips and the corresponding subgraph of overlaps."""

    def __init__(self, source, seed, max_stride):
        self.source = source
        self.capacity = source.capacity
        self.seed = seed
        self.max_stride = max_stride

    def __getitem__(self, request):
        index, views, size = request
        rng = np.random.default_rng([self.seed, index])
        folder, poses, graph = select_scene(self.source.sequences, views, rng)
        n = len(graph.valid)
        stride = rng.integers(1, min(self.max_stride, (n - 1) // (views - 1)) + 1)
        start = rng.integers(n - stride * (views - 1))
        nodes = graph.valid[start + stride * np.arange(views)]
        frames = [load_view(*get_frame(folder, poses, i), size) for i in graph.ids[nodes]]
        batch = {key: torch.stack([f[key] for f in frames]) for key in ("rgb", "c2w", "depth_z", "valid")}
        if not batch["valid"].any():
            raise ValueError(f"No valid depth in clip from {folder}")
        overlap = load_overlap(graph.path)[np.ix_(nodes, nodes)]
        batch["overlap"] = torch.from_numpy(overlap).float()
        return batch


def pose_loss(pred, batch):
    """Balance all relative poses with co-visible pairs, using one scale per clip."""
    poses, target = pred["camera_poses"], batch["c2w"]
    pairs = ~torch.eye(poses.shape[1], dtype=torch.bool, device=poses.device)
    close = (batch["overlap"] >= 0.25) & pairs
    count = close.sum((1, 2), keepdim=True)
    uniform = pairs.float() / pairs.sum()
    weights = torch.where(count > 0, 0.5 * (uniform + close / count.clamp_min(1)), uniform)

    def relative(x):
        rel = inverse(x)[:, :, None] @ x[:, None]
        t = rel[..., :3, 3]
        rms = t.square().sum(-1).mean((1, 2)).clamp_min(1e-12).sqrt()
        return rel[..., :3, :3], t / rms[:, None, None, None]

    rotation, translation = relative(poses)
    R, t = relative(target)
    dt = ((translation - t).square().sum(-1) + 1e-6).sqrt()
    dr = (0.5 * (rotation - R).square().sum((-1, -2)) + 1e-6).sqrt()
    trans = (dt * weights).sum((1, 2)).mean()
    rot = (dr * weights).sum((1, 2)).mean()

    def log_ratio(x, depth):
        centers = x[..., :3, 3]
        centered = centers - centers.mean(1, keepdim=True)
        rms = centered.square().sum(-1).mean(1).clamp_min(1e-12).sqrt()
        z = torch.stack([d[m].median() for d, m in zip(depth, batch["valid"])])
        return rms.log() - z.clamp_min(1e-6).log()

    # Tie camera motion to scene scale without optimizing the depth predictions.
    predicted = log_ratio(poses, pred["coarse_local_points"].detach()[..., 2])
    reference = log_ratio(target, batch["depth_z"])
    scale = F.smooth_l1_loss(predicted, reference, beta=0.2)
    loss = trans + rot + 0.1 * scale
    return loss, dict(translation=trans.detach(), rotation=rot.detach(), scale=scale.detach())
