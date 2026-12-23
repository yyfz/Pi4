"""Select distinct views from directed depth-overlap graphs."""

import math
from functools import lru_cache
from pathlib import Path

import numpy as np


def core_count(k):
    if k <= 3:
        return k
    if k <= 8:
        return max(3, math.ceil(k / 2))
    if k <= 16:
        return math.ceil(3 * k / 8)
    return min(8, math.ceil(k / 3))


@lru_cache(maxsize=2)
def load_overlap(path):
    with np.load(path, allow_pickle=False) as graph:
        return graph["overlap"]


class SceneGraph:
    def __init__(self, path, ids, poses):
        self.path = Path(path)
        with np.load(path, allow_pickle=False) as graph:
            if not np.array_equal(graph["ids"], ids):
                raise ValueError(f"Frame IDs changed. Rebuild {path}")
            self.fraction = graph["fraction"]
            self.median = graph["median"]
        self.poses = poses
        self.ids = ids
        self.valid = np.flatnonzero(self.fraction > 0)
        self._compact = None

    def relations(self, a, b):
        """Return the two overlap bounds, common coverage, normalized baseline and rotation."""
        overlap = load_overlap(self.path)
        forward, reverse = overlap[a, b].astype(np.float32), overlap[b, a].astype(np.float32)
        common = np.minimum(forward * self.fraction[a], reverse * self.fraction[b])
        p, q = self.poses[a], self.poses[b]
        baseline = np.linalg.norm(p[..., :3, 3] - q[..., :3, 3], axis=-1)
        baseline /= np.sqrt(self.median[a] * self.median[b])
        trace = np.einsum("...ij,...ij->...", p[..., :3, :3], q[..., :3, :3])
        angle = np.rad2deg(np.arccos(((trace - 1) / 2).clip(-1, 1)))
        return np.minimum(forward, reverse), np.maximum(forward, reverse), common, baseline, angle

    def remaining(self, nodes):
        mask = self.fraction > 0
        mask[nodes] = False
        return np.flatnonzero(mask)

    def ordinary(self, k, rng, attempts=256):
        # Expand coverage with medium/wide edges, then attach local support views.
        count = core_count(k)
        chain = count <= 2 or rng.random() < 0.8
        for _ in range(attempts):
            nodes = [int(rng.choice(self.valid))]
            depths = [0]
            cycle = False
            while len(nodes) < count:
                candidates = self.remaining(nodes)
                m, s, c, d, r = self.relations(np.array(nodes), candidates[:, None])
                if len(nodes) in (2, 5, 7):
                    target = 0.24
                    allowed = (m >= 0.15) & (m < 0.38) & (s >= 0.28) & ((d >= 0.18) | (r >= 8))
                else:
                    target = 0.42
                    allowed = (m >= 0.26) & (m < 0.62) & (s >= 0.36) & ((d >= 0.08) | (r >= 4))
                allowed &= c >= 0.005
                if chain:
                    allowed[:, :-1] = False
                else:
                    allowed &= np.array(depths) < (2 if count <= 4 else 3)
                parent = np.argmin(np.where(allowed, np.abs(m - target), np.inf), axis=1)
                links = ((m >= 0.15) & (c >= 0.005)).sum(1)
                keep = allowed.any(1)
                if chain:
                    keep &= links == 1
                if not keep.any():
                    break
                distance = 0.48 * (d / 0.8).clip(0, 1) + 0.32 * (r / 45).clip(0, 1) + 0.2 * (1 - s)
                fit = np.abs(m[np.arange(len(parent)), parent] - target)
                novelty = distance.min(1)
                if chain:
                    score = 0.55 * novelty + 0.45 * distance[:, 0] - 0.25 * fit
                else:
                    score = novelty - 0.30 * fit - 0.03 * np.array(depths)[parent]
                pool = np.flatnonzero(keep)
                top = pool[np.argsort(-score[pool], kind="stable")[:12]]
                i = int(rng.choice(top))
                nodes.append(int(candidates[i]))
                depths.append(depths[parent[i]] + 1)
                cycle |= links[i] > 1
            if len(nodes) != count:
                continue
            parent = int(rng.integers(count))
            while len(nodes) < k:
                for _ in range(count):
                    node = nodes[parent]
                    parent = (parent + 1) % count
                    candidates = self.remaining(nodes)
                    m, s, c, d, r = self.relations(node, candidates)
                    delta = np.abs(self.ids[candidates] - self.ids[node])
                    pool = np.flatnonzero(
                        (m >= 0.45)
                        & (m < 0.82)
                        & (s >= 0.56)
                        & (c >= 0.005)
                        & ((d >= 0.035) | (r >= 1.8) | (delta >= 3))
                    )
                    if not len(pool):
                        pool = np.flatnonzero((m >= 0.34) & (m < 0.86) & (s >= 0.46) & (c >= 0.005))
                    if len(pool):
                        score = (
                            -np.abs(m[pool] - 0.62)
                            + 0.08 * (d[pool] / 0.3).clip(0, 1)
                            + 0.04 * (r[pool] / 15).clip(0, 1)
                        )
                        nodes.append(int(candidates[rng.choice(pool[np.argsort(score)[-16:]])]))
                        break
                else:
                    break
            if len(nodes) == k and (chain or cycle):
                return nodes
        return None

    def hard_chain(self, k, rng):
        for _ in range(64):
            nodes = [int(rng.choice(self.valid))]
            while len(nodes) < k:
                candidates = self.remaining(nodes)
                m, _, c, d, r = self.relations(nodes[-1], candidates)
                keep = (m >= 0.03) & (m < 0.20) & (c >= 0.005) & ((d >= 0.02) | (r >= 2))
                if not keep.any():
                    break
                pool = candidates[keep]
                score = (
                    -np.abs(m[keep] - 0.08) / 0.17
                    + 0.10 * (d[keep] / 0.5).clip(0, 1)
                    + 0.05 * (r[keep] / 30).clip(0, 1)
                )
                if len(nodes) > 1:
                    old = np.array(nodes[:-1])[:, None]
                    overlap = load_overlap(self.path)
                    shortcuts = np.maximum(overlap[old, pool], overlap[pool, old]).astype(np.float32)
                    score -= 1.25 * shortcuts.max(0) + 0.50 * shortcuts.mean(0)
                nodes.append(int(rng.choice(pool[np.argsort(score)[-8:]])))
            if len(nodes) == k:
                return nodes
        return None

    def compact(self):
        # High-overlap pairs with small translation and rotation within 32 frame IDs.
        if self._compact is None:
            a = self.valid[:, None]
            b = np.searchsorted(self.ids, self.ids[a] + np.arange(-32, 33))
            b = b.clip(max=len(self.ids) - 1)
            ok = (self.ids[b] == self.ids[a] + np.arange(-32, 33)) & (self.fraction[b] > 0) & (a != b)
            a, b = np.broadcast_to(a, b.shape)[ok], b[ok]
            m, _, c, d, r = self.relations(a, b)
            keep = (m >= 0.75) & (c >= 0.05) & (d >= 0.002) & (d <= 0.04) & (r <= 2)
            score = (
                1.4 * m - 0.18 * np.abs(np.log(d.clip(min=1e-12) / math.sqrt(0.002 * 0.04))) - 0.08 * r / 2
            )
            score -= 0.04 * np.abs(self.ids[a] - self.ids[b]) / 32
            edges = [{} for _ in self.ids]
            for i, j, value in zip(a[keep], b[keep], score[keep]):
                edges[i][int(j)] = value
            self._compact = edges
        return self._compact

    def micro_motion(self, k, rng, whole):
        edges = self.compact()
        if whole:
            for anchor in rng.permutation(self.valid)[:64]:
                row = edges[anchor]
                if len(row) >= k - 1:
                    pool = np.array(list(row))[np.argsort(list(row.values()))[-max(32, k - 1) :]]
                    return [anchor, *rng.choice(pool, k - 1, replace=False)]
            return None
        for _ in range(64):
            if k <= 3:
                nodes = [int(rng.choice(self.valid))]
            else:
                ordinary = self.ordinary(k, rng, attempts=32)
                if ordinary is None:
                    continue
                nodes = ordinary[: max(core_count(k), k - max(1, round(k * 0.25)))]
            cores = nodes[: core_count(k)]
            while len(nodes) < k:
                options = sorted(
                    (j, i, score)
                    for i, a in enumerate(cores)
                    for j, score in edges[a].items()
                    if j not in nodes
                )
                if not options:
                    break
                pool = np.argsort([x[2] for x in options])[-16:]
                nodes.append(options[rng.choice(pool)][0])
            if len(nodes) == k:
                return nodes
        return None

    def connected_tree(self, k, rng):
        for root in rng.permutation(self.valid):
            nodes = [int(root)]
            frontier = []
            while len(nodes) < k:
                others = self.remaining(nodes)
                m, _, c, d, r = self.relations(nodes[-1], others)
                keep = (m >= 0.08) & (c >= 0.005) & ((d >= 0.005) | (r >= 0.5))
                score = (
                    0.62 * m
                    + 0.2 * (c / 0.04).clip(0, 1)
                    + 0.11 * (d / 0.5).clip(0, 1)
                    + 0.07 * (r / 45).clip(0, 1)
                )
                frontier.extend(zip(score[keep], others[keep]))
                frontier.sort(key=lambda edge: -edge[0])
                if not frontier:
                    break
                child = frontier[rng.integers(min(4, len(frontier)))][1]
                nodes.append(int(child))
                frontier = [entry for entry in frontier if entry[1] != child]
            if len(nodes) == k:
                return nodes
        raise ValueError(f"No connected set of {k} views in {self.path}")

    def sample(self, k, rng, stage):
        if k == 1:
            return self.ids[[rng.choice(self.valid)]]
        if k > len(self.valid):
            raise ValueError(f"Only {len(self.valid)} valid views in {self.path}")
        nodes = None
        if stage == "posttrain":
            draw = rng.random()
            if draw < 0.30:
                nodes = self.hard_chain(k, rng)
            elif draw < 0.40 and any(self.compact()):
                nodes = self.micro_motion(k, rng, False)
            elif 0.40 <= draw < 0.45 and 4 <= k <= 32 and any(len(row) >= k - 1 for row in self.compact()):
                nodes = self.micro_motion(k, rng, True)
        nodes = nodes or self.ordinary(k, rng) or self.connected_tree(k, rng)
        return self.ids[nodes]


def select_scene(scenes, k, rng):
    eligible = [scene for scene in scenes if len(scene[-1].valid) >= k]
    return eligible[rng.integers(len(eligible))]
