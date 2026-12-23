from pathlib import Path

import numpy as np

from .view_sampling import SceneGraph, select_scene

K = np.array([[320, 0, 320], [0, 320, 240], [0, 0, 1]], dtype=np.float32)


def read_poses(directory):
    # NED to right/down/forward, for both the world and camera frames.
    rows = np.loadtxt(directory / "pose_left.txt", dtype=np.float64, ndmin=2)
    z, x, y, qz, qx, qy, qw = rows.T
    pose = np.tile(np.eye(4, dtype=np.float32), (len(rows), 1, 1))
    pose[:, :3, 3] = np.stack((x, y, z), axis=1)
    pose[:, :3, :3] = np.array(
        [
            [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
            [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
            [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
        ]
    ).transpose(2, 0, 1)
    if not np.isfinite(pose).all():
        raise ValueError(f"Invalid camera pose in {directory}")
    return pose


def depth_path(directory, frame):
    return directory / "depth_left" / f"{frame:06d}_left_depth.npy"


def frame_ids(directory):
    return np.array(
        sorted(int(p.name[:6]) for p in (directory / "depth_left").glob("??????_left_depth.npy")),
        dtype=np.int32,
    )


def get_frame(folder, poses, i):
    depth = np.load(depth_path(folder, i), allow_pickle=False)
    depth[depth > 80] = 0
    return folder / "image_left" / f"{i:06d}_left.png", depth, K.copy(), poses[i]


class TartanAir:
    has_metric = True
    supervise_refiner = True

    def __init__(self, root, graph_root, trajectory):
        self.sequences = []
        root = Path(root)
        for file in sorted(root.glob(trajectory + "/pose_left.txt")):
            folder = file.parent
            name = folder.relative_to(root)
            graph = Path(graph_root) / name.with_suffix(".npz")
            command = f"python -m training.data.scene_graph {root} --trajectory {name} --output {graph_root}"
            if not graph.exists():
                raise FileNotFoundError(f"Missing {graph}. Run {command}")
            ids = frame_ids(folder)
            images = sorted(int(p.name[:6]) for p in (folder / "image_left").glob("??????_left.png"))
            poses = read_poses(folder)
            if not len(ids) or ids[-1] >= len(poses) or not np.array_equal(ids, images):
                raise ValueError(f"Check RGB, depth and poses for {folder}, then run {command}")
            try:
                view_graph = SceneGraph(graph, ids, poses[ids])
            except ValueError as exc:
                raise ValueError(f"{exc}. Run {command}") from exc
            self.sequences.append((folder, poses, view_graph))
        if not self.sequences:
            raise ValueError(f"No trajectories matching {trajectory} in {root}")

        self.capacity = max(len(scene[-1].valid) for scene in self.sequences)

    def sample(self, views, rng, stage):
        folder, poses, graph = select_scene(self.sequences, views, rng)
        for i in graph.sample(views, rng, stage):
            yield get_frame(folder, poses, i)
