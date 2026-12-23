"""Pinhole supervision. Pixels are centered at (x + .5, y + .5)."""

import torch
from torch.nn import functional as F


def inverse(pose):
    r = pose[..., :3, :3].transpose(-2, -1)
    top = torch.cat((r, -r @ pose[..., :3, 3:4]), -1)
    bottom = pose.new_tensor([0, 0, 0, 1]).expand(*pose.shape[:-2], 1, 4)
    return torch.cat((top, bottom), -2)


def homogeneous(points):
    return torch.cat((points, torch.ones_like(points[..., :1])), -1)


def transform(pose, points):
    return torch.einsum("bvij,bvhwj->bvhwi", pose, homogeneous(points))[..., :3]


def with_translation(pose, translation):
    result = pose.clone()
    result[..., :3, 3] = translation
    return result


def mean_radius(points, valid):
    masked = points.masked_fill(~valid[..., None], 0)
    count = valid.float().sum((1, 2, 3))
    radius = masked.norm(dim=-1).sum((1, 2, 3)) / (count + 1e-8)
    return torch.where(count > 0, radius.clamp_min(1e-8), 1.0)


def calibration_rays(K, height, width):
    y, x = torch.meshgrid(
        torch.arange(height, device=K.device) + 0.5, torch.arange(width, device=K.device) + 0.5, indexing="ij"
    )
    pixels = torch.stack((x, y, torch.ones_like(x)), -1)
    rays = torch.einsum("bvij,hwj->bvhwi", torch.linalg.inv(K), pixels)
    return rays[..., :2] / rays[..., 2:].clamp_min(1e-8)


def gather(values, ids):
    return values[torch.arange(ids.shape[0], device=ids.device)[:, None], ids]


def relative(poses, edges):
    return inverse(gather(poses, edges[..., 1])) @ gather(poses, edges[..., 0])


def overlap_matrix(world, local, poses, K, valid):
    """Estimate the fraction of valid samples in frame i visible in frame j."""
    b, v, h, w = valid.shape
    # Sample one pixel near each patch center. Look up its projection in the
    # full target image, since a patch corner can be up to 15 pixels away.
    points = world[:, :, 8::16, 8::16]
    mask = valid[:, None, :, 8::16, 8::16]
    xyz = torch.einsum("bvij,bnhwj->bvnhwi", inverse(poses), homogeneous(points))[..., :3]
    uvz = torch.einsum("bvij,bvnhwj->bvnhwi", K, xyz)
    norm = mean_radius(local, valid)[:, None, None, None, None]
    x, y = (uvz[..., :2] / uvz[..., 2:]).floor().long().unbind(-1)
    inside = (uvz[..., 2] > 1e-5 * norm) & (x >= 0) & (x < w) & (y >= 0) & (y < h)
    index = (y * w + x).clamp(0, h * w - 1).reshape(b, v, -1)
    target_valid = valid.flatten(2).gather(2, index).reshape_as(inside)
    sampled = local.flatten(2, 3).gather(2, index[..., None].expand(-1, -1, -1, 3))
    close = (sampled.reshape_as(xyz) - xyz).norm(dim=-1) < 0.01 * norm
    hits = (mask & inside & target_valid & close).sum((-2, -1))
    # Projection axes are [target, source]. Edges and dense warps use [source, target].
    return (hits / mask.sum((-2, -1)).clamp_min(1)).transpose(1, 2)


def choose_edges(overlap, generator=None):
    """Two strongest overlaps and one random neighbor per frame."""
    b, v, _ = overlap.shape
    frames = torch.arange(v, device=overlap.device)
    scores = overlap.clone()
    scores[:, frames, frames] = -1
    valid = scores >= 0.005
    fallback = F.one_hot(scores.argmax(-1), v)
    weights = torch.where(valid.any(-1, keepdim=True), valid, fallback).float()

    def sample(w, n):
        return torch.multinomial(w.reshape(b * v, v), n, replacement=True, generator=generator).reshape(
            b, v, n
        )

    k = min(2, v - 1)
    values, ids = scores.topk(k, dim=-1)
    top = torch.where(values >= 0.005, ids, sample(weights, k))
    remaining = valid.clone().scatter_(-1, top, False)
    extra = sample(torch.where(remaining.any(-1, keepdim=True), remaining, weights), 1)
    sources = torch.cat((top, extra), dim=-1)
    edges = torch.stack((frames[:, None].expand_as(sources), sources), -1)
    return edges.reshape(b, -1, 2), valid.gather(-1, sources).flatten(1)


def random_edges(batch, views, device, generator=None):
    ids = torch.arange(views, device=device)
    keys = torch.rand(batch, views, views, device=device, generator=generator)
    keys[:, ids, ids] = -1
    refs = keys.argsort(dim=-1, descending=True)[..., : min(3, views - 1)]
    return torch.stack((ids[:, None].expand_as(refs), refs), -1).reshape(batch, -1, 2)


def warp(depth, poses, K, edges):
    """Dense source grid and visibility, using 1% relative depth agreement."""
    b, e = edges.shape[:2]
    h, w = depth.shape[-2:]
    dst, src = edges.unbind(-1)
    y, x = torch.meshgrid(
        *(torch.linspace(-1 + 1 / n, 1 - 1 / n, n, device=depth.device) for n in (h, w)), indexing="ij"
    )
    grid = torch.stack((x, y), -1).double().reshape(1, -1, 1, 2).expand(b * e, -1, -1, -1)

    def select(tensor, idx):
        return gather(tensor, idx).flatten(0, 1)

    def read_z(idx, coords):
        return F.grid_sample(select(depth, idx)[:, None].double(), coords, align_corners=False)[:, 0, :, 0]

    z = read_z(dst, grid)
    xy = (grid[:, :, 0] + 1) * grid.new_tensor([w / 2, h / 2])
    xyz = torch.linalg.inv(select(K, dst).double()) @ (homogeneous(xy) * z[..., None]).transpose(1, 2)
    pose = (torch.linalg.inv(select(poses, src)) @ select(poses, dst)).double()
    xyz = pose[:, :3, :3] @ xyz + pose[:, :3, 3:4]
    uvz = (select(K, src).double() @ xyz).transpose(1, 2)
    uv = uvz[..., :2] / (uvz[..., 2:] + 1e-4)
    uv = 2 * uv / uv.new_tensor([w, h]) - 1
    sampled = read_z(src, uv[:, :, None])
    visible = (z > 0) & (uv.abs() < 1).all(-1) & (((sampled - xyz[:, 2]) / sampled).abs() < 0.01)
    return uv.float().reshape(b, e, h, w, 2), visible.reshape(b, e, h, w)


@torch.no_grad()
def prepare_targets(batch, stage, generator=None):
    depth, valid = batch["depth_z"], batch["valid"]
    b, v, h, w = depth.shape
    K, poses = batch["K"], batch["c2w"]
    rays = calibration_rays(K, h, w)
    world = transform(poses, homogeneous(rays) * depth[..., None])
    origin = inverse(poses[:, 0])
    world = torch.einsum("bij,bvhwj->bvhwi", origin, homogeneous(world))[..., :3]
    poses = torch.einsum("bij,bvjk->bvik", origin, poses)
    norm = mean_radius(world, valid)
    world = world / norm[:, None, None, None, None]
    poses = with_translation(poses, poses[..., :3, 3] / norm[:, None, None])
    local = transform(inverse(poses), world)
    gt = dict(
        local=local,
        poses=poses,
        valid=valid,
        rays=rays,
        norm=norm,
        metric=batch["has_metric"],
        refine=batch["supervise_refiner"],
    )
    if v == 1:
        return gt
    overlap = overlap_matrix(world, local, poses, K, valid)
    edges, edge_mask = choose_edges(overlap, generator)
    refs = edges if stage == "pretrain" else random_edges(b, v, depth.device, generator)
    # Limit the temporary double-precision grids for long sequences.
    chunks = [warp(local[..., 2], poses, K, part) for part in edges.split(max(1, 12 // b), dim=1)]
    grid, visible = (torch.cat(parts, dim=1) for parts in zip(*chunks))
    return dict(gt, edges=edges, refs=refs, grid=grid, visible=visible, edge_mask=edge_mask)
