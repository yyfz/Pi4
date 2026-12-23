"""Build directed overlap graphs from unmodified RGB-D datasets."""

import argparse
from pathlib import Path

import numpy as np
import torch

from . import blendedmvs, tartanair


def reduce_frame(frame):
    path, z, K, pose = frame
    if not path.is_file():
        raise FileNotFoundError(path)
    H, W = z.shape
    h, w = (round(s * 64 / max(H, W)) for s in (H, W))
    depth = z[(np.arange(h) * H // h)[:, None], np.arange(w) * W // w]
    depth[~np.isfinite(depth) | (depth <= 0)] = 0
    K[0] *= w / W
    K[1] *= h / H
    return depth, K, pose


@torch.no_grad()
def directed_overlap(depth, K, poses, median, device):
    """Fraction of valid source points that project to consistent target depths."""
    z, K, poses, median = (torch.as_tensor(x, device=device) for x in (depth, K, poses, median))
    n, h, w = z.shape
    y, x = torch.meshgrid(
        torch.arange(h, device=device) + 0.5, torch.arange(w, device=device) + 0.5, indexing="ij"
    )
    xy = torch.stack((x, y, torch.ones_like(x))).flatten(1)
    z = z.flatten(1)
    rays = torch.linalg.inv(K) @ xy
    xyz = rays * z[:, None]
    R, t = poses[:, :3, :3], poses[:, :3, 3]
    valid = z > 0
    count = valid.sum(1).clamp_min(1)
    result = torch.zeros(n, n, dtype=torch.float16, device=device)
    # Bound temporary storage independently of the sequence length.
    block = 64 if device.type == "cuda" else 8
    for i in range(0, n, block):
        a = slice(i, i + block)
        for j in range(0, n, block):
            b = slice(j, j + block)
            rotation = R[b].transpose(-1, -2)
            relative = rotation @ R[a, None]
            shift = rotation @ (t[a, None] - t[b])[..., None]
            projected = K[b] @ (relative @ xyz[a, None] + shift)
            d = projected[:, :, 2]
            # Pixel i has center i + 0.5 and occupies [i, i + 1).
            uv = projected[:, :, :2] / d[:, :, None].clamp_min(1e-6)
            u, v = uv.floor().long().unbind(2)
            keep = valid[a, None] & (d > 1e-6) & (u >= 0) & (v >= 0) & (u < w) & (v < h)
            indices = (u + v * w).clamp(0, h * w - 1)
            target = z[b].expand(len(relative), -1, -1).gather(2, indices)
            scale = (median[a, None] * median[b]).sqrt()
            consistent = (target - d).abs() <= 0.03 * torch.maximum(d, target) + 0.005 * scale[..., None]
            result[a, b] = (keep & (target > 0) & consistent).sum(2) / count[a, None]
    result.fill_diagonal_(0)
    return result.cpu().numpy()


def build_graph(directory, output, device, dataset):
    if dataset == "tartanair":
        ids = tartanair.frame_ids(directory)
        poses = tartanair.read_poses(directory)
        frames = (tartanair.get_frame(directory, poses, i) for i in ids)
    else:
        ids = blendedmvs.frame_ids(directory)
        frames = (blendedmvs.get_frame(directory, i) for i in ids)
    if not len(ids):
        raise ValueError(f"No depth files in {directory}")
    depth, K, poses = [np.stack(x) for x in zip(*(reduce_frame(f) for f in frames))]
    fraction = (depth > 0).mean((1, 2)).astype(np.float32)
    median = np.array([np.median(d[d > 0]) if (d > 0).any() else 0 for d in depth], np.float32)
    overlap = directed_overlap(depth, K, poses, median, device)
    output.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(output, ids=ids, overlap=overlap, median=median, fraction=fraction)
    print(
        output,
        len(ids),
        "frames,",
        int((fraction > 0).sum()),
        "valid,",
        np.count_nonzero(overlap),
        "directed edges",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--dataset", choices=("tartanair", "blendedmvs"), default="tartanair")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trajectory", default="*/*/P*")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    pattern = args.trajectory + "/pose_left.txt" if args.dataset == "tartanair" else "*/cams/pair.txt"
    files = sorted(args.root.glob(pattern))
    if not files:
        parser.error(f"No files matching {pattern} in {args.root}")
    for file in files:
        scene = file.parent if args.dataset == "tartanair" else file.parents[1]
        if args.dataset == "blendedmvs" and scene.name in blendedmvs.VALIDATION:
            continue
        build_graph(
            scene,
            args.output / scene.relative_to(args.root).with_suffix(".npz"),
            torch.device(args.device),
            args.dataset,
        )
