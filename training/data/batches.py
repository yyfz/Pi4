"""Draw one synchronized view count and one rank-local image shape per update."""

import numpy as np


def probabilities(values):
    p = np.asarray(values, dtype=np.float64)
    if not np.all(np.isfinite(p) & (p >= 0)) or not np.isclose(p.sum(), 1, rtol=0, atol=1e-9):
        raise ValueError("Sampling probabilities must be nonnegative and sum to one")
    return p / p.sum()


class BatchSampler:
    def __init__(self, cfg, rank=0, world=1, start=0):
        self.rank, self.world, self.start = rank, world, start
        self.steps, self.seed = cfg["steps"], cfg["seed"]
        self.sizes = [(h, w) for w, h in cfg["resolution"]]
        self.weights = probabilities(cfg["resolution_sampling_weights"])
        if len(self.weights) != len(self.sizes) or any(n < 16 or n % 16 for size in self.sizes for n in size):
            raise ValueError("Give each resolution a weight and use positive multiples of 16")
        policy = cfg["image_num_sampling"]
        lo, hi = policy["short_range"]
        if not 2 <= lo <= hi:
            raise ValueError("short_range must start at two or more views")
        distribution = {}
        if policy.get("singleton_probability", 0):
            if cfg["stage"] != "posttrain":
                raise ValueError("Single-view training is supported only in post-training")
            distribution[1] = policy["singleton_probability"]
        for k in range(lo, hi + 1):
            distribution[k] = policy["short_probability"] / (hi - lo + 1)
        for k, weight in sorted(policy.get("long_probabilities", {}).items()):
            if k <= hi:
                raise ValueError("Long view counts must exceed short_range")
            distribution[k] = weight
        self.counts = np.array(list(distribution))
        self.probs = probabilities(list(distribution.values()))
        self.budget = cfg["max_img_per_gpu"]
        if self.budget < max(self.counts):
            raise ValueError("The image budget must accommodate every configured view count")

    def __len__(self):
        return self.steps - self.start

    def __iter__(self):
        # Replay at most one epoch of cheap draws on resume. Prefetch has no effect.
        for first in range(self.start // 1000 * 1000, self.steps, 1000):
            seed = self.seed + (first // 1000) * 100
            shared = np.random.default_rng(seed)
            # Keep rank 0 independent of the shared draw and the sample/colour streams.
            local = np.random.default_rng([seed, self.rank, 2])
            for step in range(first, min(first + 1000, self.steps)):
                k = int(shared.choice(self.counts, p=self.probs))
                size = self.sizes[local.choice(len(self.sizes), p=self.weights)]
                if step >= self.start:
                    yield [
                        ((step * self.budget + i) * self.world + self.rank, k, size)
                        for i in range(self.budget // k)
                    ]
