"""CPU checks with synthetic calibrated views and the example graph."""

import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np
import torch
import yaml
from PIL import Image
from safetensors.torch import load_file

from pi4.models.decoder import TimeGates
from pi4.models.geometry import MatchingHead
from pi4.models.heads import PointHead
from train import arguments, optimization
from training.checkpoints import matching_path, save_checkpoint
from training.data.batches import BatchSampler
from training.data.mixed import load_view
from training.data.scene_graph import directed_overlap
from training.data.view_sampling import SceneGraph
from training.geometry import overlap_matrix, prepare_targets
from training.losses import fit_scale, geometry_loss, matching_loss, point_loss, visible_pixels, weighted_loss


def example(stage, *, overlap=True, views=3):
    b, v, h, w = 2, views, 32, 48
    poses = torch.eye(4).repeat(b, v, 1, 1)
    poses[..., 0, 3] = torch.arange(v) * (0.05 if overlap else 20)
    K = torch.tensor([[32.0, 0, 24], [0, 32, 16], [0, 0, 1]]).repeat(b, v, 1, 1)
    depth = torch.full((b, v, h, w), 2.0)
    eligible = torch.tensor([True, False])
    batch = {
        "c2w": poses,
        "K": K,
        "depth_z": depth,
        "valid": depth > 0,
        "has_metric": eligible,
        "supervise_refiner": eligible,
    }
    return prepare_targets(batch, stage, torch.Generator().manual_seed(7))


def predictions(gt):
    torch.manual_seed(99)
    q = gt["local"]
    perturbed = q + torch.randn_like(q) * 0.01
    poses = gt["poses"].clone()
    poses[:, 1, 0, 3] += 0.02
    return {
        "coarse_local_points": perturbed.requires_grad_(),
        "camera_poses": poses.requires_grad_(),
        "rays": (gt["rays"] + 0.01).requires_grad_(),
        "match_logits": torch.zeros(*gt["edges"].shape[:2], 6, 6, requires_grad=True),
    }


class GeometryTests(unittest.TestCase):
    def test_single_source_recipe(self):
        path = Path(__file__).resolve().parents[1] / "configs/posttrain.yaml"
        with patch("sys.argv", ["train.py", "--config", str(path), "--dataset", "tartanair"]):
            _, cfg = arguments()
        original = yaml.safe_load(path.read_text())
        self.assertEqual(cfg["datasets"], {"tartanair": original["datasets"]["tartanair"]})
        self.assertTrue(cfg["refiner"] and cfg["metric"])

    def test_overlap_direction_and_target_validity(self):
        # Identical cameras, but only one third of the second image has depth.
        y, x = torch.meshgrid(torch.arange(32) + 0.5, torch.arange(48) + 0.5, indexing="ij")
        points = torch.stack((x, y, torch.ones_like(x)), -1).repeat(1, 2, 1, 1, 1)
        poses = torch.eye(4).repeat(1, 2, 1, 1)
        K = torch.eye(3).repeat(1, 2, 1, 1)
        valid = torch.ones(1, 2, 32, 48, dtype=torch.bool)
        valid[:, 1, :, 16:] = False
        overlap = overlap_matrix(points, points, poses, K, valid)
        torch.testing.assert_close(overlap, torch.tensor([[[1.0, 1 / 3], [1.0, 1.0]]]))

    def test_two_pixel_warps_keep_both_matching_directions(self):
        # Two pixels of parallax in either direction on a fronto-parallel plane.
        poses = torch.eye(4).repeat(4, 2, 1, 1)
        poses[:, 1, :2, 3] = torch.tensor([[2, 0], [-2, 0], [0, 2], [0, -2]]) * (2 / 320)
        K = torch.tensor([[320.0, 0, 24], [0, 320, 16], [0, 0, 1]]).repeat(4, 2, 1, 1)
        depth = torch.full((4, 2, 32, 48), 2.0)
        flags = torch.ones(4, dtype=torch.bool)
        batch = dict(c2w=poses, K=K, depth_z=depth, valid=depth > 0, has_metric=flags, supervise_refiner=flags)
        for stage in ("pretrain", "posttrain"):
            with self.subTest(stage=stage):
                gt = prepare_targets(batch, stage, torch.Generator().manual_seed(7))
                self.assertTrue(gt["edge_mask"].all())
                self.assertTrue(torch.equal(visible_pixels(gt), gt["visible"]))
                logits = torch.zeros(*gt["edges"].shape[:2], 6, 6, requires_grad=True)
                matching_loss(logits, gt).backward()
                self.assertTrue((logits.grad.abs().sum((-2, -1)) > 0).all())

    def test_scale_fit_ignores_invalid_and_outliers(self):
        p = torch.ones(2, 1, 1, 8, 3, requires_grad=True)
        q = p.detach() * torch.tensor([2.0, 5.0]).view(2, 1, 1, 1, 1)
        q[..., 3:, :] = 100
        valid = torch.ones_like(p[..., 0], dtype=torch.bool)
        valid[..., 4:] = False
        fit = fit_scale(p, q, torch.ones_like(valid).float(), valid)
        torch.testing.assert_close(fit, torch.tensor([2.0, 5.0]))
        self.assertFalse(fit.requires_grad)

    def test_matching_and_pretraining_weights(self):
        gt = example("pretrain")
        pred = predictions(gt)
        logits = pred["match_logits"]
        loss, d = geometry_loss(pred, gt, "pretrain")
        self.assertAlmostEqual(d["matching"].item(), math.log(6), places=5)
        expected = (
            1.5 * d["local"]
            + 0.75 * d["pgm"]
            + 1.5 * d["relative"]
            + 0.15 * d["camera"]
            + 0.05 * d["matching"]
        )
        torch.testing.assert_close(loss, expected)
        loss.backward()
        self.assertGreater(logits.grad.abs().sum().item(), 0)

    def test_posttrain_matching(self):
        gt = example("posttrain")
        head = MatchingHead()
        head.load_state_dict(load_file(matching_path("yyfz233/Pi4")))
        self.assertAlmostEqual(head.temperature.item(), 0.1)
        pred = predictions(gt)
        patches = torch.randn(6, 6, 1024, requires_grad=True)
        pred["match_logits"] = head(patches, gt["edges"])
        total, terms = geometry_loss(pred, gt, "posttrain")
        self.assertGreater(terms["matching"], 0)
        total.backward()
        self.assertGreater(patches.grad.norm(), 0)
        self.assertGreater(head.query.weight.grad.norm(), 0)
        self.assertGreater(head.key.weight.grad.norm(), 0)

    def test_no_overlap(self):
        for stage in ("pretrain", "posttrain"):
            gt = example(stage, overlap=False)
            pred = predictions(gt)
            loss, d = geometry_loss(pred, gt, stage)
            self.assertTrue(loss.isfinite())
            self.assertFalse(gt["visible"].any())
            self.assertEqual(d["matching"], 0)
            if stage == "pretrain":
                self.assertEqual(d["relative"], 0)
            else:
                self.assertGreater(d["relative"], 0)
                self.assertEqual(d["relative_pgm"], 0)
                self.assertEqual(d["consistency"], 0)

    def test_visibility_fallback_is_per_sequence(self):
        for stage in ("pretrain", "posttrain"):
            with self.subTest(stage=stage):
                gt = example(stage)
                # The rough overlap check misses all edges in the first sequence.
                gt["edge_mask"].zero_()
                gt["edge_mask"][1, 0] = True
                alone = {k: v[:1] for k, v in gt.items()}
                visible = visible_pixels(gt)
                self.assertTrue(torch.equal(visible[:1], visible_pixels(alone)))
                self.assertTrue(torch.equal(visible[0], gt["visible"][0]))
                self.assertTrue(torch.equal(visible[1, 0], gt["visible"][1, 0]))
                self.assertFalse(visible[1, 1:].any())
                pred = predictions(gt)
                loss, _ = geometry_loss(pred, gt, stage)
                (grad,) = torch.autograd.grad(loss, pred["match_logits"])
                self.assertGreater(grad[0].abs().sum(), 0)
                self.assertGreater(grad[1, 0].abs().sum(), 0)
                self.assertFalse(grad[1, 1:].any())

    def test_refined_loss_reaches_rays_and_cameras(self):
        gt = example("posttrain")
        pred = predictions(gt)
        base, _ = geometry_loss(pred, gt, "posttrain")
        z = pred["coarse_local_points"][:1, ..., 2].detach().log()
        pred["log_depths"] = [z.clone().requires_grad_() for _ in range(3)]
        full, d = geometry_loss(pred, gt, "posttrain")
        self.assertEqual(d["refiner_count"], 3)
        torch.testing.assert_close(full - base, d["round_1"])
        (full - base).backward()
        for x in [pred["rays"], pred["camera_poses"], *pred["log_depths"]]:
            self.assertTrue(x.grad.isfinite().all())
            self.assertGreater(x.grad[0].abs().sum().item(), 0)
        for x in (pred["rays"], pred["camera_poses"]):
            torch.testing.assert_close(x.grad[1], torch.zeros_like(x.grad[1]))

    def test_metric_target_and_empty_supervision(self):
        gt = example("posttrain")
        pred = predictions(gt)
        pred["coarse_local_points"] = (gt["local"] * 2).requires_grad_()
        base, d = geometry_loss(pred, gt, "posttrain")
        expected = (
            1.5 * (d["local"] + 0.5 * d["pgm"])
            + 1.5 * d["relative"]
            + 0.25 * d["consistency"]
            + 0.75 * d["relative_pgm"]
            + 0.15 * d["camera"]
            + 0.05 * d["matching"]
            + 0.1 * d["ray"]
        )
        torch.testing.assert_close(base, expected)
        pred["log_metric"] = torch.full((2,), 0.5, requires_grad=True)
        full, d = geometry_loss(pred, gt, "posttrain")
        target = gt["norm"][0] / 2
        torch.testing.assert_close(d["metric"], (math.log1p(math.exp(0.5)) - target.log1p()).square())
        torch.testing.assert_close(full - base, 0.1 * d["metric"])
        coarse = pred["coarse_local_points"]
        (base_grad,) = torch.autograd.grad(base, coarse)
        full_grad, metric_grad = torch.autograd.grad(full, (coarse, pred["log_metric"]))
        self.assertEqual(metric_grad[1], 0)
        self.assertGreater(metric_grad[0].abs(), 0)
        torch.testing.assert_close(full_grad, base_grad, rtol=1e-6, atol=1e-10)
        gt["metric"] = gt["refine"] = torch.zeros(2, dtype=torch.bool)
        loss, d = geometry_loss(dict(pred, log_depths=[]), gt, "posttrain")
        torch.testing.assert_close(loss, base)
        self.assertEqual(d["metric_count"], 0)
        self.assertEqual(d["refiner_count"], 0)

    def test_point_scale_invariance(self):
        gt = example("posttrain")
        p = predictions(gt)

        def objective(k):
            poses = p["camera_poses"].clone()
            poses[..., :3, 3] *= k
            return weighted_loss(point_loss(p["coarse_local_points"] * k, poses, gt, "posttrain")[0])

        torch.testing.assert_close(objective(1), objective(4))

    def test_loop_intervals_span_full_range(self):
        short, long = (TimeGates.intervals(n, "cpu") for n in (8, 16))
        torch.testing.assert_close(short[-1], long[-1])
        torch.testing.assert_close(short[:-1, 64:], short[1:, :64])
        self.assertFalse(torch.equal(short, long[:8]))

    def test_subpixel_initialization(self):
        head = PointHead(confidence=False)
        for block in head.points.resamplers:
            for param in block[0].parameters():
                self.assertTrue(torch.equal(param, param[::4].repeat_interleave(4, 0)))
        conv = head.points.resamplers[0][0]
        with torch.no_grad():
            conv.weight[0].add_(1)
        self.assertFalse(torch.equal(conv.weight[0], conv.weight[1]))

    def test_optimizer_groups_and_schedule(self):
        model = torch.nn.Module()
        model.encoder = torch.nn.Linear(3, 3)
        model.encoder.projection = torch.nn.Linear(3, 2)
        model.encoder.residual_scales = torch.nn.Parameter(torch.ones(2, 3))
        model.depth_refiner = torch.nn.Linear(2, 1)
        model.depth_refiner.feature_projector = torch.nn.Linear(2, 2)
        cfg = dict(stage="posttrain", encoder_lr=2e-6, lr=1.5e-5, refiner_lr=2e-5, steps=10)
        opt, scheduler = optimization(model, cfg)
        groups = {id(p): g for g in opt.param_groups for p in g["params"]}
        self.assertEqual(groups[id(model.encoder.weight)]["max_lr"], 2e-6)
        self.assertEqual(groups[id(model.encoder.projection.weight)]["max_lr"], 1.5e-5)
        self.assertEqual(groups[id(model.depth_refiner.weight)]["max_lr"], 1.5e-5)
        self.assertEqual(
            groups[id(model.depth_refiner.feature_projector.weight)]["group_name"], "projector"
        )
        self.assertEqual(groups[id(model.encoder.residual_scales)]["weight_decay"], 0)
        self.assertEqual(groups[id(model.encoder.bias)]["weight_decay"], 0)
        self.assertEqual(groups[id(model.encoder.weight)]["weight_decay"], 0.05)
        for _ in range(cfg["steps"] - 1):
            opt.step()
            scheduler.step()
        for group in opt.param_groups:
            self.assertAlmostEqual(group["lr"] / group["max_lr"], 0.01)
            self.assertEqual(group["betas"], (0.95, 0.999))
        for n in (1, 5, 40, 1000):
            opt, _ = optimization(model.encoder, dict(cfg, stage="pretrain", steps=n))
            if n == 1000:
                self.assertAlmostEqual(opt.param_groups[0]["lr"] / cfg["lr"], 0.001)

    def test_single_view(self):
        gt = example("posttrain", views=1)
        self.assertNotIn("edges", gt)
        pred = {
            "coarse_local_points": (gt["local"] + 0.01).requires_grad_(),
            "rays": (gt["rays"] + 0.01).requires_grad_(),
            "log_metric": torch.zeros(2, requires_grad=True),
            "log_depths": [gt["local"][:1, ..., 2].log().requires_grad_() for _ in range(3)],
        }
        loss, terms = geometry_loss(pred, gt, "posttrain", checkpointing=True)
        self.assertFalse(set(terms) & {"camera", "relative", "relative_pgm", "consistency", "matching"})
        self.assertEqual(terms["refiner_count"], 1)
        expected = 1.5 * terms["local"] + 0.75 * terms["pgm"] + 0.1 * terms["ray"]
        torch.testing.assert_close(loss, expected + terms["refiner"] + 0.1 * terms["metric"])
        loss.backward()
        for value in [pred["rays"], pred["log_metric"], pred["coarse_local_points"], *pred["log_depths"]]:
            self.assertTrue(value.grad.isfinite().all())

    def test_buckets_and_resume(self):
        for stage in ("pretrain", "posttrain"):
            path = Path(__file__).resolve().parents[1] / f"configs/{stage}.yaml"
            cfg = yaml.safe_load(path.read_text())
            cfg["steps"] = 2051
            first, second = [list(BatchSampler(cfg, rank, 2)) for rank in (0, 1)]
            self.assertEqual(second[933:], list(BatchSampler(cfg, 1, 2, start=933)))
            self.assertEqual(len({batch[0][2] for batch in first}), 11)
            expected = set(range(2, 25))
            if stage == "posttrain":
                expected.update([1, 32, 48, 64])
            self.assertEqual({batch[0][1] for batch in first}, expected)
            # Check the joint distribution. Marginals alone miss coupled RNG streams.
            longest = [min(b[0][2]) for b in first if b[0][1] == max(expected)]
            self.assertTrue(any(size < 384 for size in longest))
            self.assertTrue(any(size >= 384 for size in longest))
            self.assertEqual(first[1005:], list(BatchSampler(cfg, 0, 2, start=1005)))
            self.assertTrue(any(a[0][2] != b[0][2] for a, b in zip(first, second)))
            for a, b in zip(first, second):
                self.assertEqual(a[0][1], b[0][1])
                self.assertTrue(set(i for i, _, _ in a).isdisjoint(i for i, _, _ in b))
                for batch in (a, b):
                    self.assertEqual(len(batch), cfg["max_img_per_gpu"] // batch[0][1])
                    self.assertEqual(len({(k, size) for _, k, size in batch}), 1)

    @patch("torch.cuda.get_rng_state", return_value=torch.zeros(1, dtype=torch.uint8))
    def test_checkpoint_retry_after_interrupted_save(self, _cuda_rng):
        model = torch.nn.Linear(2, 2)
        model.matching = torch.nn.Linear(2, 1)
        optimizer = torch.optim.AdamW(model.parameters())
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1)
        with TemporaryDirectory() as root:
            folder = Path(root) / "run"
            final = folder / "step-000007"

            def save():
                save_checkpoint(folder, model, optimizer, scheduler, {}, 7, 0, 1)

            with patch("torch.save", side_effect=OSError("interrupted")):
                with self.assertRaisesRegex(OSError, "interrupted"):
                    save()
            self.assertEqual(list(folder.iterdir()), [])
            # A hard kill can leave an older attempt on disk.
            stale = final.with_suffix(".partial")
            stale.mkdir()
            save()
            self.assertTrue(stale.is_dir())
            self.assertEqual(
                {p.name for p in final.iterdir()}, {"model.safetensors", "matching.safetensors", "training.pt"}
            )
            self.assertEqual(torch.load(final / "training.pt", weights_only=True)["step"], 7)
            with self.assertRaises(FileExistsError):
                save()

    def test_graph_pixel_centers(self):
        # Adjacent columns have incompatible depths. A displacement below
        # half a pixel must keep every sample in its original column.
        depth = torch.full((2, 8, 8), 2.0)
        depth[:, :, 1::2] = 4.0
        K = torch.tensor([[32.0, 0, 4], [0, 32, 4], [0, 0, 1]]).repeat(2, 1, 1)
        poses = torch.eye(4).repeat(2, 1, 1)
        for tx in (0.0, 0.025):
            poses[1, 0, 3] = tx
            overlap = directed_overlap(depth, K, poses, torch.full((2,), 3.0), torch.device("cpu"))
            np.testing.assert_array_equal(overlap, [[0, 1], [1, 0]])

    def test_projection_after_odd_crop(self):
        # A resize to 49 x 33 leaves one extra column and row on the right and bottom.
        rng = Mock()
        rng.beta.return_value = 1.0
        rng.integers.return_value = 1
        depth = np.ones((64, 96), np.float32)
        K = np.array([[64, 0, 48], [0, 64, 32], [0, 0, 1]], np.float32)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "rgb.png"
            Image.new("RGB", (96, 64)).save(path)
            view = load_view(path, depth, K, np.eye(4), (32, 48), rng)
        self.assertEqual(tuple(view["rgb"].shape), (3, 32, 48))
        np.testing.assert_allclose(view["K"], [[33, 0, 24.2578125], [0, 33, 16.2578125], [0, 0, 1]])

    def test_graph_order_and_connectivity(self):
        file = Path(__file__).resolve().parents[1] / "training/graphs/abandonedfactory/Easy/P000.npz"
        ids = np.arange(2176)
        # Synthetic poses let this test run without a dataset download.
        poses = np.tile(np.eye(4, dtype=np.float32), (len(ids), 1, 1))
        poses[:, 0, 3] = ids * 0.1
        graph = SceneGraph(file, ids, poses)
        rng = np.random.default_rng(1)
        for _ in range(32):
            chosen = graph.sample(4, rng, "posttrain")
            self.assertEqual(len(set(chosen)), 4)
            for i, frame in enumerate(chosen[1:], start=1):
                overlap, _, common, _, _ = graph.relations(frame, chosen[:i])
                self.assertTrue(np.any((overlap >= 0.03) & (common >= 0.005)))
        with self.assertRaisesRegex(ValueError, "Frame IDs"):
            SceneGraph(file, ids[1:], poses[1:])


if __name__ == "__main__":
    unittest.main()
