"""Check the post-training example without downloading weights or data."""

import unittest

import torch

from pi4.models.decoder import GeometryDecoder
from pi4.models.layers import patch_positions
from pi4.models.loopmap import LoopMapAdapter
from training.loopmap import pose_loss


class LoopMapTests(unittest.TestCase):
    def test_zero_init_and_final_pass_gradients(self):
        torch.manual_seed(7)
        decoder = GeometryDecoder().requires_grad_(False).eval()
        decoder.register_tokens.zero_()
        tokens = torch.randn(2, 4, 1024)
        positions = patch_positions(2, 2, 2, "cpu")

        def run(outer):
            return decoder(tokens, positions, 1, 2, steps=2, outer_steps=outer, checkpointing=True)[0]

        baseline = run(1)
        with self.assertRaisesRegex(ValueError, "enable_loopmap"):
            run(2)
        decoder.adapter = LoopMapAdapter()
        fusion = decoder.adapter.fusion
        self.assertIsInstance(fusion, torch.nn.Linear)
        self.assertEqual(fusion.weight.shape, (1024, 2048))
        self.assertEqual(fusion.bias.shape, (1024,))
        self.assertFalse(fusion.weight.any() or fusion.bias.any())
        for attn in (decoder.adapter.frame_attn, decoder.adapter.global_attn):
            for down, up in (attn.q, attn.k, attn.v, attn.o):
                self.assertEqual(down.weight.shape, (64, 1024))
                self.assertEqual(up.weight.shape, (1024, 64))
        self.assertEqual(sum(p.numel() for p in decoder.parameters() if p.requires_grad), 3_146_752)
        passes = []
        hook = decoder.frame_block.register_forward_pre_hook(
            lambda *_: passes.append(torch.is_grad_enabled())
        )
        output = run(3)
        hook.remove()
        self.assertEqual(passes, [False] * 4 + [True] * 2)
        torch.testing.assert_close(output, baseline, atol=0, rtol=0)
        output.square().mean().backward()
        for name, p in decoder.named_parameters():
            if not name.startswith("adapter."):
                self.assertIsNone(p.grad)
                continue
            self.assertTrue(p.grad.isfinite().all(), name)
            # Fusion and the LoRA up projections learn on the first step.
            self.assertEqual(bool(p.grad.any()), name.startswith("adapter.fusion.") or ".1." in name, name)
        optimizer = torch.optim.AdamW(decoder.adapter.parameters(), lr=1e-3)
        optimizer.step()
        optimizer.zero_grad()
        self.assertFalse(torch.equal(run(1), run(2)))
        run(2).square().mean().backward()
        for name, p in decoder.adapter.named_parameters():
            self.assertTrue(p.grad.isfinite().all() and p.grad.any(), name)

    def test_relative_pose_and_detached_depth(self):
        target = torch.eye(4).repeat(2, 3, 1, 1)
        target[:, :, 0, 3] = torch.arange(3)
        depth = torch.ones(2, 3, 4, 4)
        overlap = torch.zeros(2, 3, 3)
        overlap[0, 0, 1] = 0.5
        batch = dict(c2w=target, depth_z=depth, valid=depth > 0, overlap=overlap)
        # A different origin and unit per trajectory must cancel.
        scale = torch.tensor([2.0, 5.0])
        poses = target.clone()
        poses[..., :3, 3] = poses[..., :3, 3] * scale[:, None, None] + 3
        points = torch.ones(*depth.shape, 3) * scale[:, None, None, None, None]
        pred = dict(camera_poses=poses, coarse_local_points=points.requires_grad_())
        loss, terms = pose_loss(pred, batch)
        self.assertAlmostEqual(terms["scale"].item(), 0)
        self.assertAlmostEqual(loss.item(), 0.002)
        poses[:, 1, 0, 3] += 0.5
        poses.requires_grad_()
        changed, _ = pose_loss(pred, batch)
        self.assertGreater(changed, loss)
        changed.backward()
        self.assertIsNone(points.grad)
        self.assertTrue(poses.grad.isfinite().all())
        self.assertTrue(poses.grad.flatten(1).abs().sum(1).gt(0).all())
