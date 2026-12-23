"""Geometry training on a single GPU or with torchrun."""

import argparse
import os
from pathlib import Path

import torch
import torch.distributed as dist
import yaml
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader

from pi4 import Pi4Geometry
from training.checkpoints import initialize_dino, matching_path, restore_checkpoint, save_checkpoint
from training.data.batches import BatchSampler
from training.data.blendedmvs import BlendedMVS
from training.data.mixed import MixedDataset
from training.data.tartanair import TartanAir
from training.geometry import prepare_targets
from training.loopmap import TrajectoryClips, pose_loss
from training.losses import geometry_loss


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--dataset", help="Use only this dataset from the recipe, e.g. tartanair")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--init", help="Local safetensors file, directory or Hugging Face model ID")
    parser.add_argument("--heads-from", help="Optional source of post-training metric and refiner weights")
    parser.add_argument("--resume", type=Path, help="Same-stage checkpoint directory")
    parser.add_argument("--no-refiner", action="store_true")
    parser.add_argument("--no-metric", action="store_true")
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    if args.dataset is not None:
        source = cfg["datasets"].get(args.dataset)
        if not source or not source.get("root"):
            parser.error(f"No configured dataset named {args.dataset!r} in {args.config}")
        cfg["datasets"] = {args.dataset: source}
    post = cfg["stage"] == "posttrain"
    if not post and cfg["stage"] != "pretrain":
        parser.error("stage must be pretrain or posttrain")
    if not post and (args.heads_from or args.no_refiner or args.no_metric):
        parser.error("Optional heads are only available for post-training")
    loopmap = "loopmap" in cfg
    if loopmap:
        if not post or args.heads_from:
            parser.error("LoopMap requires posttrain and uses only the coarse Pi4 model")
        schedule = cfg["loopmap"]["outer_steps"]
        if not schedule or any(not isinstance(k, int) or k < 2 for k in schedule):
            parser.error("Train with at least two outer steps so the fusion receives gradients")
        if cfg["loopmap"]["max_stride"] < 1 or cfg["image_num_sampling"].get("singleton_probability"):
            parser.error("LoopMap requires a positive max_stride and multi-view clips")
        # Adapter checkpoints depend on the same frozen base, including on resume.
        cfg["init"] = args.init or cfg["init"]
    elif args.resume and (args.init or args.heads_from):
        parser.error("Use --resume on its own to restore the entire training state")
    cfg["refiner"] = post and not loopmap and not args.no_refiner
    cfg["metric"] = post and not loopmap and not args.no_metric
    if args.steps is not None:
        cfg["steps"] = args.steps
    if min(cfg["steps"], cfg["save_every"]) < 1:
        parser.error("steps and save_every must be positive")
    args.output = args.output or Path("outputs") / ("loopmap" if loopmap else cfg["stage"])
    return args, cfg


def dataset(cfg, root):
    sources, weights = [], []
    for name, params in cfg["datasets"].items():
        if not params or not params.get("root"):
            continue
        path = root / params["root"]
        if name == "tartanair":
            source = TartanAir(path, params["graphs"], params["trajectory"])
        elif name == "blendedmvs":
            source = BlendedMVS(path, params["graphs"])
        else:
            raise ValueError(f"Unknown dataset {name}")
        sources.append(source)
        weights.append(params["weight"])
    if not sources:
        raise ValueError("Configure at least one dataset root")
    if "loopmap" in cfg:
        if len(sources) != 1 or not isinstance(sources[0], TartanAir):
            raise ValueError("The LoopMap example expects a single TartanAir source")
        return TrajectoryClips(sources[0], cfg["seed"], cfg["loopmap"]["max_stride"])
    if cfg["refiner"] and not any(s.supervise_refiner for s in sources):
        raise ValueError("No eligible refiner data. Use --no-refiner.")
    if cfg["metric"] and not any(s.has_metric for s in sources):
        raise ValueError("No metric data. Use --no-metric.")
    return MixedDataset(sources, weights, cfg["seed"], cfg["stage"])


def build_model(args, cfg):
    if "loopmap" in cfg:
        print(f"Frozen geometry from {cfg['init']}")
        return Pi4Geometry.from_pretrained(cfg["init"], refiner=False, metric=False).enable_loopmap()
    if args.resume:
        return Pi4Geometry(refiner=cfg["refiner"], metric=cfg["metric"], matching=True)
    source = args.init or cfg["init"]
    if cfg["stage"] == "pretrain":
        print(f"Initializing encoder and shared blocks from {source}")
        model = Pi4Geometry(matching=True)
        initialize_dino(model, source)
        return model
    print(f"Geometry from {source}")
    matching = matching_path(source)
    print(f"Matching from {matching}")
    for head in ("metric", "refiner"):
        if cfg[head]:
            print(f"{head} from {args.heads_from or source}")
    return Pi4Geometry.from_pretrained(
        source,
        metric=cfg["metric"],
        refiner=cfg["refiner"],
        heads_from=args.heads_from,
        matching_path=matching,
    )


def optimization(model, cfg):
    rates = {"geometry": cfg["lr"]}
    if "loopmap" not in cfg:
        rates["encoder"] = cfg["encoder_lr"]
        if cfg["stage"] == "posttrain":
            rates["projector"] = rates["refiner"] = min(cfg["refiner_lr"], cfg["lr"])
    groups = {}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if name.startswith("encoder.") and not name.startswith("encoder.projection."):
            group = "encoder"
        elif name.startswith("depth_refiner.feature_projector."):
            group = "projector"
        elif name.startswith("depth_refiner."):
            group = "refiner"
        else:
            group = "geometry"
        # Each residual_scales tensor stacks two one-dimensional LayerScale vectors.
        decay = parameter.ndim > 1 and not name.endswith((".bias", ".residual_scales"))
        groups.setdefault((group, decay), []).append(parameter)
    optimizer = torch.optim.AdamW(
        [
            dict(params=params, group_name=group, lr=rates[group], weight_decay=0.05 if decay else 0.0)
            for (group, decay), params in groups.items()
        ],
        betas=(0.9, 0.999),
        fused=True,
    )
    pretrain = cfg["stage"] == "pretrain"
    # A one-update warmup would give OneCycleLR a zero-length first phase.
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=[group["lr"] for group in optimizer.param_groups],
        total_steps=cfg["steps"],
        pct_start=0.025 if pretrain and cfg["steps"] > 40 else 0.0,
        div_factor=1000.0 if pretrain else 1.0,
        final_div_factor=100.0,
        base_momentum=0.85,
        max_momentum=0.95,
    )
    return optimizer, scheduler


def loop_steps(device):
    # sqrt(U) has a Beta(2, 1) distribution.
    value = torch.rand((), device=device)
    if dist.is_initialized():
        dist.broadcast(value, src=0)
    return 8 + round(8 * value.sqrt().item())


def skip_empty_heads(model, terms):
    # An AdamW step with zero gradients would still apply momentum and decay.
    for key, module in (("metric_count", model.metric_head), ("refiner_count", model.depth_refiner)):
        if module is not None and terms[key].item() == 0:
            module.zero_grad(set_to_none=True)


def train(args, cfg, device, rank, world):
    torch.manual_seed(cfg["seed"])
    data = dataset(cfg, args.data_root)
    batches = BatchSampler(cfg, rank, world)
    if data.capacity < max(batches.counts):
        raise ValueError("No scene has enough views for the longest configured sequence")
    loopmap = cfg.get("loopmap")
    model = build_model(args, cfg).to(device)
    if loopmap:
        # Keep the frozen encoder in evaluation mode (no positional jitter).
        print("Trainable adapter parameters:", sum(p.numel() for p in model.parameters() if p.requires_grad))
    else:
        model.train()
    optimizer, scheduler = optimization(model, cfg)
    torch.manual_seed(cfg["seed"] + rank)
    start = 0
    if args.resume:
        start = restore_checkpoint(args.resume, model, optimizer, scheduler, cfg, rank, world)
        if start >= cfg["steps"]:
            raise ValueError("Training already complete. Use --init for a fresh schedule.")
    # Each index determines the entire sample, independently of worker prefetch.
    batches.start = start
    loader = DataLoader(
        data,
        batch_sampler=batches,
        num_workers=cfg["workers"],
        pin_memory=True,
        generator=torch.Generator().manual_seed(cfg["seed"] + rank),
    )
    net = model
    if world > 1:
        net = DistributedDataParallel(
            model, device_ids=[device.index], find_unused_parameters=cfg["refiner"] or 1 in batches.counts
        )
    for step, batch in enumerate(loader, start=start + 1):
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        optimizer.zero_grad(set_to_none=True)
        if loopmap:
            schedule = loopmap["outer_steps"]
            outer = schedule[(step - 1) % len(schedule)]
            loops = 16
            pred = net(batch["rgb"], steps=loops, outer_steps=outer, checkpointing=cfg["checkpointing"])
            loss, terms = pose_loss(pred, batch)
        else:
            gt = prepare_targets(batch, cfg["stage"])
            loops = loop_steps(device)
            pred = net(
                batch["rgb"],
                steps=loops,
                edges=gt.get("edges"),
                refine=gt["refine"] & gt["valid"].flatten(1).any(1),
                checkpointing=cfg["checkpointing"],
            )
            loss, terms = geometry_loss(pred, gt, cfg["stage"], checkpointing=cfg["checkpointing"])
            del gt
        loss.backward()
        skip_empty_heads(model, terms)
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        if step <= 5 or step % 10 == 0:
            # Round details exist only on ranks with eligible sequences.
            stats = {"loss": loss.detach(), **{k: v for k, v in terms.items() if not k.startswith("round_")}}
            if cfg["refiner"]:
                stats.setdefault("refiner", loss.new_zeros(()))
            keys = sorted(stats)
            avg = torch.stack([stats[k] for k in keys])
            if world > 1:
                dist.all_reduce(avg)
                avg /= world
            if rank == 0:
                values = " ".join(f"{k}={v:.7g}" for k, v in zip(keys, avg.tolist()))
                if loopmap:
                    values = f"outer_steps={outer} {values}"
                shape = tuple(batch["depth_z"].shape)
                print(
                    f"step={step} batch_views_hw={shape} loops={loops} grad_norm={norm.item():.5g} {values}",
                    flush=True,
                )
        del loss, pred
        if step % cfg["save_every"] == 0 or step == cfg["steps"]:
            save_checkpoint(args.output, model, optimizer, scheduler, cfg, step, rank, world)


def main():
    args, cfg = arguments()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Training requires a CUDA GPU with BF16 support")
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0")))
    torch.cuda.set_device(device)
    rank, world = int(os.environ.get("RANK", "0")), int(os.environ.get("WORLD_SIZE", "1"))
    if world > 1:
        dist.init_process_group("nccl", device_id=device)
    try:
        train(args, cfg, device, rank, world)
    finally:
        if world > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
