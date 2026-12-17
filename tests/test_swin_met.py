import tempfile
import unittest
from pathlib import Path

import torch
from torch.nn import functional as F

from eval import ForecastRun
from met_lfm.model import MeTLFM, SpatialBlock
from scripts.h20.train768 import PARAMS, PlanMeT, production_config


class SwinMeTTest(unittest.TestCase):
    def test_full_plan(self):
        root = Path(__file__).resolve().parents[1]
        cfg = production_config(root / "configs/met_sevir_768_swin.yaml")
        with torch.device("meta"):
            model = PlanMeT(cfg["model_args"], cfg["data_args"])
        self.assertEqual(sum(p.numel() for p in model.parameters() if p.requires_grad), PARAMS)
        self.assertEqual(model.weight_decay, 0.01)
        for net in (model.velocity, model.ema):
            self.assertEqual(net.patch_grid, 24)
            self.assertEqual(net.memory_layers, (6, 12))
            self.assertEqual([b.window_size for b in net.blocks], [8] * 18)
            self.assertEqual([b.shift_size for b in net.blocks], [0, 4] * 9)
            self.assertEqual([b.drop_path for b in net.blocks], [0.2 * (i / 17) for i in range(18)])

    def test_temporal_drop_path_and_legacy_weights(self):
        block = SpatialBlock(16, 4, drop_path=0.5)
        torch.manual_seed(42)
        branch = torch.ones(32 * 13, 4, 16)
        a, b = (block._drop_path(branch, 13).view(32, -1) for _ in range(2))
        self.assertTrue(torch.equal(a, a[:, :1].expand_as(a)))
        self.assertEqual(set(a.unique().tolist()), {0.0, 2.0})
        self.assertFalse(torch.equal(a, b))
        args = dict(dim=16, num_heads=4, depth=3, memory_layers=[2], memory_dim=8,
                    latent_size=8, patch_size=2, window_size=2, shift_size=1)
        old = MeTLFM(args, {}).eval()
        new = MeTLFM(dict(args, drop_path_rate=0.2, weight_decay=0.01), {}).eval()
        new.load_state_dict(old.state_dict(), strict=True)
        inputs = torch.randn(2, 13, 4, 8, 8), torch.randn(2, 4, 8, 8), torch.rand(2)
        torch.testing.assert_close(new(*inputs), old(*inputs), rtol=0, atol=0)
        new.train()(*inputs).square().mean().backward()
        self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in new.velocity.parameters()))
        with self.assertRaisesRegex(ValueError, "drop_path_rate"):
            MeTLFM(dict(args, drop_path_rate=1), {})

    def test_windows_match_dense_nonwrapping_mask_and_gradients(self):
        # Independent reference in original spatial order, including corners and edges.
        grid = 24
        coords = torch.cartesian_prod(torch.arange(grid), torch.arange(grid))
        for shift in (0, 4):
            with self.subTest(shift=shift):
                block = SpatialBlock(16, 4, grid, 8, shift)
                x = torch.randn(2, grid**2, 16, requires_grad=True)
                actual = block(x)
                regions = (coords - shift) // 8
                mask = (regions[:, None] == regions[None, :]).all(dim=-1)
                qkv = block.qkv(block.attention_norm(x)).view(2, grid**2, 3, 4, 4)
                q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind()
                attn = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
                expected = x + block.attention_out(attn.transpose(1, 2).reshape_as(x))
                expected = expected + block.mlp(expected)
                torch.testing.assert_close(actual, expected)
                weight = torch.randn_like(x)
                torch.testing.assert_close(torch.autograd.grad(actual, x, weight)[0],
                                           torch.autograd.grad(expected, x, weight)[0])

    def test_training_rollout_and_checkpoint_identity(self):
        args = dict(dim=16, num_heads=4, depth=4, memory_layers=[2], memory_dim=8,
                    latent_size=12, patch_size=2, window_size=2, shift_size=1)
        data = dict(in_frames=3, out_frames=1)
        model = MeTLFM(args, data)
        history = torch.randn(2, 3, 4, 12, 12)
        future = torch.randn(2, 1, 4, 12, 12)
        loss = model._flow_loss((history, future), model.velocity)
        loss.backward()
        for name, param in model.velocity.named_parameters():
            self.assertIsNotNone(param.grad, name)
            self.assertTrue(param.grad.isfinite().all(), name)

        state = dict(state_dict=model.state_dict(), hyper_parameters=dict(model_args=args))
        legacy = {k: v for k, v in args.items() if k not in ("window_size", "shift_size")}
        global_model = MeTLFM(legacy, data)
        global_model.load_state_dict(state["state_dict"], strict=True)
        with self.assertRaisesRegex(ValueError, "window_size"):
            global_model.on_load_checkpoint(state)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "swin.ckpt"
            torch.save(state, path)
            cfg = dict(model_args=args, data_args=data, eval_args={})
            run = ForecastRun(cfg, path, "cpu", rollout=2, members=1, seed=42)
            out = run.model.forecast_latents(history, n_frames=2, steps=2)
            self.assertEqual(out.shape, (2, 2, 4, 12, 12))
            self.assertTrue(out.isfinite().all())
            for key, wrong in (("window_size", legacy), ("shift_size", dict(args, shift_size=0))):
                with self.assertRaisesRegex(ValueError, key):
                    ForecastRun(dict(cfg, model_args=wrong), path, "cpu", rollout=2, members=1, seed=42)

    def test_invalid_windows(self):
        for window, shift in ((5, 2), (0, 4), (8, -1), (8, 8)):
            with self.subTest(window=window, shift=shift), self.assertRaises(ValueError):
                MeTLFM(dict(window_size=window, shift_size=shift), {})


if __name__ == "__main__":
    unittest.main()
