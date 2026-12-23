from io import BytesIO

import numpy as np
import torch
from PIL import Image, ImageEnhance
from torch.utils.data import Dataset


def augment_rgb(image, rng):
    """Per-view color jitter, JPEG compression and resize blur."""
    for op in (ImageEnhance.Brightness, ImageEnhance.Contrast, ImageEnhance.Color):
        image = op(image).enhance(rng.uniform(0.7, 1.3))
    hue, sat, value = image.convert("HSV").split()
    shift = int(rng.uniform(-0.1, 0.1) * 255)
    hue = hue.point([(i + shift) % 256 for i in range(256)])
    image = Image.merge("HSV", (hue, sat, value)).convert("RGB")
    gamma = rng.uniform(0.7, 1.3)
    image = image.point([int(255 * (i / 255) ** gamma) for i in range(256)] * 3)
    if rng.random() < 0.5:
        with BytesIO() as stream:
            image.save(stream, format="JPEG", quality=int(rng.integers(20, 100)))
            image = Image.open(stream).convert("RGB")
    if rng.random() < 0.5:
        ratio = rng.uniform(0.25, 1.0)
        small = tuple(int(d * ratio) for d in image.size)
        mode = rng.choice([Image.Resampling.LANCZOS, Image.Resampling.BICUBIC, Image.Resampling.BILINEAR])
        image = image.resize(small, Image.Resampling.LANCZOS).resize(image.size, int(mode))
    return image


def load_view(path, depth, K, c2w, size, rng=None, photo_rng=None):
    """Crop about the principal point, jitter focal length, resize and center crop."""
    h, w = size
    H, W = depth.shape
    center = K[:2, 2].round().astype(int)
    window = 2 * np.minimum(center, [W, H] - center)
    if np.any(window <= 0):
        raise ValueError(f"Principal point outside {path}")
    crop = window if rng is None else np.floor(window * (0.9 + 0.1 * rng.beta(0.5, 0.5))).astype(int)
    origin = center - window // 2 + (window - crop) // 2
    jitter = 0 if rng is None else rng.integers(16)
    scale = max((np.array([w, h]) + jitter) / crop) + 1e-8
    resized = np.floor(crop * scale).astype(int)
    margin = (resized - [w, h]) / 2
    K = K.copy()
    K[:2, 2] += 0.5 - origin
    K[:2] *= scale
    K[:2, 2] -= (crop * scale - resized) / 2
    K[:2, 2] -= 0.5
    # Use the integer crop origin applied to the pixels, including odd margins.
    x, y = margin.round().astype(int)
    K[:2, 2] -= (x, y)
    with Image.open(path) as im:
        if im.size != (W, H):
            raise ValueError(f"Image and depth dimensions differ for {path}")
        im = im.convert("RGB").crop((*origin, *(origin + crop)))
        mode = Image.Resampling.LANCZOS if scale < 1 else Image.Resampling.BICUBIC
        rgb = im.resize(tuple(resized), mode).crop((x, y, x + w, y + h))
        if photo_rng is not None:
            rgb = augment_rgb(rgb, photo_rng)
    # Top-left nearest-neighbor resize for Z. Read just the final window.
    sx, sy = 1 / (resized / crop)
    cols = origin[0] + (np.arange(x, x + w) * sx).astype(int)
    rows = origin[1] + (np.arange(y, y + h) * sy).astype(int)
    depth = depth[rows[:, None], cols]
    valid = np.isfinite(depth) & (depth > 0)
    depth[~valid] = 0
    return {
        "rgb": torch.from_numpy(np.array(rgb)).permute(2, 0, 1).float() / 255,
        "depth_z": torch.from_numpy(depth),
        "valid": torch.from_numpy(valid),
        "K": torch.from_numpy(K),
        "c2w": torch.from_numpy(c2w),
    }


class MixedDataset(Dataset):
    """Sample a source that can supply the requested number of distinct views."""

    def __init__(self, sources, weights, seed, stage):
        self.sources = sources
        self.weights = np.asarray(weights, dtype=float)
        if (
            not sources
            or len(sources) != len(weights)
            or not np.all(np.isfinite(self.weights) & (self.weights > 0))
        ):
            raise ValueError("Specify positive sampling weights and at least one dataset")
        self.seed, self.stage = seed, stage
        self.capacity = max(s.capacity for s in sources)

    def __getitem__(self, request):
        index, k, size = request
        rng = np.random.default_rng([self.seed, index])
        photo_rng = np.random.default_rng([self.seed, index, 1])
        weights = self.weights * [source.capacity >= k for source in self.sources]
        if weights.sum() == 0:
            raise ValueError(f"No dataset can supply {k} distinct views")
        source = self.sources[rng.choice(len(self.sources), p=weights / weights.sum())]
        for _ in range(16):
            frames = [load_view(*f, size, rng, photo_rng) for f in source.sample(k, rng, self.stage)]
            if all(frame["valid"].any() for frame in frames):
                batch = {key: torch.stack([f[key] for f in frames]) for key in frames[0]}
                return dict(batch, has_metric=source.has_metric, supervise_refiner=source.supervise_refiner)
        raise ValueError(f"No valid depth after 16 attempts in {type(source).__name__}")
