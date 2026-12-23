"""Initialization, portable geometry weights and training state."""

from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch import nn

from pi4.models.geometry import checkpoint_path


def matching_path(source):
    """Continue a local training export's head, or use the bundled Pi4 head."""
    path = Path(source)
    if path.is_file():
        path = path.parent
    local = path / "matching.safetensors"
    return local if local.is_file() else Path(__file__).with_name("matching.safetensors")


def dino_block(reader, index):
    def get(key):
        return reader.get_tensor(f"layer.{index}.{key}").float()

    q, v = (get(f"attention.{k}_proj.bias") for k in "qv")
    state = {
        "attn.qkv.weight": torch.cat([get(f"attention.{k}_proj.weight") for k in "qkv"]),
        "attn.qkv.bias": torch.cat([q, torch.zeros_like(q), v]),
        "residual_scales": torch.stack([get(f"layer_scale{i}.lambda1") for i in (1, 2)]),
    }
    for src, dst in (
        ("norm1", "norm1"),
        ("norm2", "norm2"),
        ("attention.o_proj", "attn.proj"),
        ("mlp.up_proj", "mlp.fc1"),
        ("mlp.down_proj", "mlp.fc2"),
    ):
        for field in ("weight", "bias"):
            state[f"{dst}.{field}"] = get(f"{src}.{field}")
    return state


@torch.no_grad()
def initialize_dino(model, source):
    """Keep the first 18 encoder blocks. All 24 contribute to the shared decoder."""
    encoder, decoder = model.encoder, model.geometry_decoder
    with safe_open(checkpoint_path(source), framework="pt") as reader:
        get = reader.get_tensor
        encoder.prefix_tokens.copy_(
            torch.cat([get("embeddings.cls_token"), get("embeddings.register_tokens")], 1)
        )
        for module, prefix in [(encoder.patch_embed, "embeddings.patch_embeddings"), (encoder.norm, "norm")]:
            module.load_state_dict({k: get(f"{prefix}.{k}") for k in ("weight", "bias")})
        sums = [{}, {}]
        for i in range(24):
            state = dino_block(reader, i)
            if i < len(encoder.blocks):
                encoder.blocks[i].load_state_dict(state)
            accum = sums[i % 2]
            for key, value in state.items():
                if key != "residual_scales":
                    accum[key] = accum.get(key, 0) + value
    encoder.projection.weight.zero_()
    encoder.projection.weight[:, 1024:].copy_(torch.eye(1024))
    encoder.projection.bias.zero_()
    nn.init.normal_(decoder.register_tokens, std=1e-6)
    for block, total in zip((decoder.frame_block, decoder.global_block), sums):
        state = block.state_dict()
        state.update({name: value / 12 for name, value in total.items()})
        block.load_state_dict(state)
        block.residual_scales.fill_(0.01)
    decoder.readout.load_state_dict(decoder.frame_block.state_dict())
    for gates in (decoder.frame_gates, decoder.global_gates):
        gates.encoding.copy_(gates.intervals(16, gates.encoding.device))
        gates.proj[-1].weight.zero_()
        gates.proj[-1].bias.zero_()


def export_geometry(model, path):
    state = {
        k: v.detach().cpu().contiguous()
        for k, v in model.state_dict().items()
        if not k.startswith("matching.")
    }
    modules = sorted({k.split(".")[0] for k in state})
    save_file(state, str(path), metadata={"architecture": "Pi4Geometry", "modules": ",".join(modules)})


def save_checkpoint(folder, model, optimizer, scheduler, config, step, rank, world):
    """Publish the learned weights alongside the state needed for resume."""
    import torch.distributed as dist

    rng = (torch.get_rng_state(), torch.cuda.get_rng_state())
    states = [rng] * world
    if world > 1:
        dist.all_gather_object(states, rng)
    if rank == 0:
        folder = Path(folder) / f"step-{step:06d}"
        if folder.exists():
            raise FileExistsError(f"Checkpoint already exists: {folder}")
        folder.parent.mkdir(parents=True, exist_ok=True)
        # A killed writer may leave its staging directory behind. Each attempt
        # gets a fresh sibling so publishing the complete checkpoint is atomic.
        with TemporaryDirectory(dir=folder.parent, prefix=f".{folder.name}.", suffix=".partial") as path:
            temp = Path(path)
            if "loopmap" in config:
                save_file(model.geometry_decoder.adapter.state_dict(), temp / "loopmap.safetensors")
            else:
                export_geometry(model, temp / "model.safetensors")
                save_file(model.matching.state_dict(), temp / "matching.safetensors")
            torch.save(
                {
                    "step": step,
                    "config": config,
                    "rng": states,
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                },
                temp / "training.pt",
            )
            temp.rename(folder)
        print(f"Saved {folder}", flush=True)
    if world > 1:
        dist.barrier()


def restore_checkpoint(folder, model, optimizer, scheduler, config, rank, world):
    if "loopmap" not in config and not (folder / "matching.safetensors").is_file():
        raise ValueError("Resume requires matching.safetensors. Use --init for a geometry-only export.")
    state = torch.load(folder / "training.pt", mmap=True, map_location="cpu", weights_only=True)
    if (
        config != state["config"]
        or world != len(state["rng"])
        or list(config["datasets"]) != list(state["config"]["datasets"])
    ):
        raise ValueError("Resume requires the same recipe and world size. Use --init for a new run.")
    if "loopmap" in config:
        model.geometry_decoder.adapter.load_state_dict(load_file(folder / "loopmap.safetensors"))
    else:
        weights = load_file(folder / "model.safetensors")
        matching = load_file(folder / "matching.safetensors")
        weights.update({f"matching.{key}": value for key, value in matching.items()})
        model.load_state_dict(weights, strict=True)
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    cpu, gpu = state["rng"][rank]
    torch.set_rng_state(cpu)
    torch.cuda.set_rng_state(gpu)
    return state["step"]
