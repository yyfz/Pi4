from pathlib import Path

import numpy as np

from .view_sampling import SceneGraph, select_scene

VALIDATION = {
    "5b7a3890fc8fcf6781e2593a",
    "5c189f2326173c3a09ed7ef3",
    "5b950c71608de421b1e7318f",
    "5a6400933d809f1d8200af15",
    "59d2657f82ca7774b1ec081d",
    "5ba19a8a360c7c30c1c169df",
    "59817e4a1bd4b175e7038d19",
}


def read_pfm(path):
    with path.open("rb") as f:
        if f.readline().strip() != b"Pf":
            raise ValueError(f"Expected single-channel PFM at {path}")
        w, h = map(int, f.readline().split())
        scale = float(f.readline())
        values = np.fromfile(f, "<f4" if scale < 0 else ">f4")
    return values.reshape(h, w)[::-1].astype(np.float32)


def frame_ids(scene):
    return np.array(
        sorted(int(f.stem) for f in (scene / "rendered_depth_maps").glob("????????.pfm")), dtype=np.int32
    )


def read_camera(scene, i):
    camera = (scene / "cams" / f"{i:08d}_cam.txt").read_text().split()
    w2c = np.array(camera[1:17], np.float32).reshape(4, 4)
    K = np.array(camera[18:27], np.float32).reshape(3, 3)
    near, _, _, far = map(float, camera[27:31])
    return K, np.linalg.inv(w2c), near, far


def get_frame(scene, i):
    K, pose, near, far = read_camera(scene, i)
    depth = read_pfm(scene / "rendered_depth_maps" / f"{i:08d}.pfm")
    step = (far - near) / 128
    depth[(depth <= near + step) | (depth > far - 2 * step)] = 0
    if near <= 0 or far <= near:
        depth.fill(0)
    return scene / "blended_images" / f"{i:08d}.jpg", depth, K, pose


class BlendedMVS:
    has_metric = False
    supervise_refiner = False

    def __init__(self, root, graph_root):
        self.sequences = []
        for path in sorted(Path(root).glob("*/cams/pair.txt")):
            scene = path.parents[1]
            if scene.name in VALIDATION:
                continue
            graph = Path(graph_root) / f"{scene.name}.npz"
            try:
                ids = frame_ids(scene)
                poses = np.stack([read_camera(scene, i)[1] for i in ids])
                self.sequences.append((scene, SceneGraph(graph, ids, poses)))
            except (FileNotFoundError, ValueError) as exc:
                raise ValueError(
                    f"Check {graph}. Run python -m training.data.scene_graph {root} --dataset blendedmvs --output {graph_root}"
                ) from exc
        if not self.sequences:
            raise ValueError(f"No training scenes in {root}")
        self.capacity = max(len(scene[-1].valid) for scene in self.sequences)

    def sample(self, views, rng, stage):
        scene, graph = select_scene(self.sequences, views, rng)
        for i in graph.sample(views, rng, stage):
            yield get_frame(scene, i)
