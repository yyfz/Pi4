"""Geometry objectives shared by pretraining and post-training."""

import torch
import torch.distributed as dist
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .geometry import (
    gather,
    homogeneous,
    inverse,
    mean_radius,
    relative,
    transform,
    with_translation,
)


def depth_weights(depth, valid):
    dims = (-2, -1)
    avg = (depth * valid).mean(dims, keepdim=True) / (valid.float().mean(dims, keepdim=True) + 1e-7)
    return (depth.clamp_min(0.1 * avg) + 1e-6).reciprocal()


@torch.no_grad()
def fit_scale(pred, target, weights, valid):
    """Weighted L1 fit through the origin. Subsample valid points per sequence."""
    samples = []
    for p, q, w, mask in zip(pred, target, weights, valid):
        values = torch.cat((p, q, w[..., None]), -1)[mask]
        if not len(values):
            values = values.new_ones(1, values.shape[-1])
        samples.append(F.interpolate(values.T[None], size=4096, mode="nearest")[0].T)
    x, y, w = torch.stack(samples).split((pred.shape[-1], target.shape[-1], 1), -1)
    w = w.expand_as(x).flatten(1)
    x, y = x.flatten(1), y.flatten(1)
    ratios, order = (y * x.sign() / x.abs().clamp_min(1e-7)).sort(-1)
    mass = (w * x.abs()).gather(-1, order)
    slope = 2 * mass.cumsum(-1) - mass.sum(-1, keepdim=True)
    index = torch.searchsorted(slope, torch.zeros_like(slope[:, :1]))
    return ratios.gather(-1, index.clamp_max(x.shape[1] - 1)).squeeze(-1).abs()


def masked_mean(values, mask):
    selected = values[mask]
    return selected.sum() / max(selected.numel(), 1)


def gradient_loss(p, q, valid, rotations=None):
    """Compare depth-normalized point differences away from depth discontinuities."""
    valid = valid & (q[..., 2] > 1e-6) & q.isfinite().all(-1)
    z = q[..., 2].flatten(0, 1)[:, None]
    mask = valid.flatten(0, 1)[:, None]

    def pool(x):
        return F.max_pool2d(x.masked_fill(~mask, -torch.inf), 3, 1, 1)

    edges = ((pool(z) + pool(-z)) / z).nan_to_num() > 0.03
    valid = valid & ~edges.reshape_as(valid)

    def tangent(x, rotation, axis):
        depth = x[..., 2].unfold(axis, 2, 1).amin(-1).clamp_min(1e-6)
        grad = x.diff(dim=axis) / depth[..., None]
        if rotation is not None:
            grad = torch.einsum("beij,behwj->behwi", rotation, grad)
        return grad

    terms = []
    for axis in (2, 3):
        rp, rq = rotations or (None, None)
        keep = valid.unfold(axis, 2, 1).all(-1)
        error = (tangent(p, rp, axis) - tangent(q, rq, axis)).norm(dim=-1)[keep]
        if error.numel():
            terms.append(error.mean())
    return sum(terms) / len(terms) if terms else p.sum() * 0


def weighted_error(p, q, depth, valid):
    return masked_mean((p - q).abs() * depth_weights(depth, valid)[..., None], valid)


def visible_pixels(gt):
    mask = gt["edge_mask"]
    # Fall back to dense visibility only for sequences with no valid coarse edge.
    fallback = ~mask.any(dim=1, keepdim=True)
    return gt["visible"] & (mask | fallback)[..., None, None]


def point_loss(points, cameras, gt, stage):
    q, valid = gt["local"], gt["valid"]
    norm = mean_radius(points, valid)
    p = points / norm[:, None, None, None, None]
    weights = depth_weights(q[..., 2], valid)
    scale = fit_scale(p, q, weights, valid)
    aligned = p * scale[:, None, None, None, None]
    local = masked_mean((aligned - q).abs() * weights[..., None], valid)
    pgm = gradient_loss(aligned, q, valid)

    if valid.shape[1] == 1:
        return {"local": local, "pgm": pgm}, None, scale, norm.detach()

    pose = with_translation(cameras, cameras[..., :3, 3] / norm.detach()[:, None, None])
    pose = with_translation(pose, pose[..., :3, 3] * scale[:, None, None])
    refs = gt["refs"]
    dst = refs[..., 0]
    target = gather(q, dst)
    depth = target[..., 2]
    keep = gather(valid, dst) & (depth > 0)
    visible = visible_pixels(gt)
    if stage == "pretrain":
        keep = keep & visible
    rel = weighted_error(
        transform(relative(pose, refs), gather(aligned, dst)),
        transform(relative(gt["poses"], refs), target),
        depth,
        keep,
    )
    terms = {"local": local, "pgm": pgm, "relative": rel}
    if stage == "posttrain":
        edges, grid = gt["edges"], gt["grid"]
        dst, src = edges.unbind(-1)
        target, prediction = gather(q, dst), gather(aligned, dst)
        depth = target[..., 2]
        keep = visible & gather(valid, dst) & (depth > 0)
        warp = F.grid_sample(
            gather(aligned, src).flatten(0, 1).movedim(-1, 1), grid.flatten(0, 1), align_corners=False
        )
        rp, rq = relative(pose, edges), relative(gt["poses"], edges)
        consistency = weighted_error(
            transform(rp, prediction),
            warp.movedim(1, -1).reshape_as(target),
            depth,
            keep & (grid.abs() <= 1).all(-1),
        )
        rel_pgm = gradient_loss(prediction, target, keep, (rp[..., :3, :3], rq[..., :3, :3]))
        terms.update(consistency=consistency, relative_pgm=rel_pgm)
    return terms, pose, scale, norm.detach()


def weighted_loss(terms):
    """Apply direct supervision once. Refinement rounds supply only point terms."""
    return (
        0.05 * terms.get("matching", 0)
        + 1.5 * (terms["local"] + 0.5 * terms["pgm"])
        + 0.15 * terms.get("camera", 0)
        + 1.5 * terms.get("relative", 0)
        + 0.25 * terms.get("consistency", 0)
        + 0.75 * terms.get("relative_pgm", 0)
        + 0.1 * terms.get("ray", 0)
    )


def camera_loss(poses, target, stage):
    pairs = ~torch.eye(poses.shape[1], device=poses.device, dtype=torch.bool)

    def pairwise(x):
        return (inverse(x)[:, :, None] @ x[:, None])[:, pairs][..., :3, :]

    p, q = pairwise(poses), pairwise(target)
    rot = p[..., :3].transpose(-1, -2) @ q[..., :3]
    cosine = (rot.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2
    rotation = cosine.clamp(-1 + 1e-6, 1 - 1e-6).acos().mean()
    if stage == "pretrain":
        return rotation + 100 * F.huber_loss(p[..., 3], q[..., 3], delta=0.1)
    return rotation + 4 * F.l1_loss(p[..., 3], q[..., 3])


def matching_loss(logits, gt):
    grid = gt["grid"].flatten(0, 1).movedim(-1, 1)
    h, w = [s // 16 for s in grid.shape[-2:]]
    xy = F.interpolate(grid, (h, w), mode="bilinear", align_corners=False)
    x, y = ((xy + 1) * 0.5).flatten(2).unbind(1)
    x, y = (x * w - 0.5).round().long(), (y * h - 0.5).round().long()
    visible = visible_pixels(gt).flatten(0, 1).float()
    keep = F.interpolate(visible[:, None], (h, w), mode="nearest").flatten(1).bool()
    keep &= (x >= 0) & (y >= 0) & (x < w) & (y < h)
    ids = y.clamp(0, h - 1) * w + x.clamp(0, w - 1)
    scores = logits.float().flatten(0, 1).log_softmax(-1)
    return -masked_mean(scores.gather(-1, ids[..., None]).squeeze(-1), keep)


def global_weight(count):
    """DDP averages gradients. Weight local sums by world size / global count."""
    total = count.detach().float().clone()
    world = 1
    if dist.is_initialized():
        dist.all_reduce(total)
        world = dist.get_world_size()
    return world / total.clamp_min(1), total


@torch.no_grad()
def metric_targets(points, gt, scale, norm):
    q, valid = gt["local"], gt["valid"]
    eligible = gt["metric"] & valid.flatten(1).any(1)
    if (eligible & (scale == 0)).any():
        z = points[..., 2:] / norm[:, None, None, None, None]
        mask = valid & points.isfinite().all(-1) & (z[..., 0] > 0)
        if (eligible & (scale == 0) & ~mask.flatten(1).any(1)).any():
            raise ValueError("Metric alignment requires positive predicted depth")
        fallback = fit_scale(z, q[..., 2:], depth_weights(q[..., 2], valid), mask)
        scale = torch.where(scale == 0, fallback, scale)
    target = scale / norm * gt["norm"]
    keep = eligible & target.isfinite() & (target > 0)
    return target, keep


def geometry_loss(pred, gt, stage, *, checkpointing=False):
    def evaluate(points, cameras, targets):
        if checkpointing:
            return checkpoint(point_loss, points, cameras, targets, stage, use_reentrant=False)
        return point_loss(points, cameras, targets, stage)

    points, cameras = pred["coarse_local_points"], pred.get("camera_poses")
    terms, poses, scale, norm = evaluate(points, cameras, gt)
    if poses is not None:
        terms["camera"] = camera_loss(poses, gt["poses"], stage)
        terms["matching"] = matching_loss(pred["match_logits"], gt)
    if stage == "posttrain":
        error = (pred["rays"] - gt["rays"]).abs().mean(-1)
        terms["ray"] = masked_mean(error, error.isfinite())
    total = weighted_loss(terms)
    if "log_metric" in pred:
        target, keep = metric_targets(points, gt, scale, norm)
        factor, terms["metric_count"] = global_weight(keep.sum())
        error = F.softplus(pred["log_metric"].flatten()[keep]) - target[keep].log1p()
        terms["metric"] = error.square().sum() * factor
    if "log_depths" in pred:
        selected = gt["refine"] & gt["valid"].flatten(1).any(1)
        count = (selected[:, None] & gt["valid"].flatten(2).any(-1)).sum()
        factor, terms["refiner_count"] = global_weight(count)
        if selected.any():
            subset = {k: v[selected] for k, v in gt.items()}
            rays = homogeneous(pred["rays"][selected])
            selected_poses = None if cameras is None else cameras[selected]
            rounds = []
            for i, log_z in enumerate(pred["log_depths"]):
                refined = rays * log_z.exp()[..., None]
                value = weighted_loss(evaluate(refined, selected_poses, subset)[0])
                terms[f"round_{i + 1}"] = value
                rounds.append(value)
            terms["refiner"] = torch.stack(rounds).mean() * count * factor
            total = total + terms["refiner"]
    if "metric" in terms:
        total = total + 0.1 * terms["metric"]
    return total, {k: v.detach() for k, v in terms.items()}
