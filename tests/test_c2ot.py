"""Conditional OT assignment and the single-step Pure Swin-MeT control."""
from pathlib import Path
import unittest
from unittest.mock import patch

import torch
import yaml

from met_lfm.comparison import check_pair
from met_lfm.config import load_config
from met_lfm.model import MeTLFM, c2ot_noise
from scripts.h20.train768 import production_config


CONFIGS = Path(__file__).resolve().parents[1] / "configs"
BASE = "met_sevir_768_swin_in6_h100_2gpu"
RUN = "met_sevir_768_swin_in6_c2ot_h100_2gpu"


class ConditionalTransportTest(unittest.TestCase):
    def test_only_noise_moves_and_history_changes_the_solution(self):
        # A three-cycle distinguishes a permutation from its inverse.
        target = torch.tensor([0., 1., 2.]).view(3, 1, 1, 1)
        noise = target[[2, 0, 1]]
        same = torch.ones(3, 2, 1, 1, 1)
        different = torch.eye(3).view(3, 3, 1, 1, 1)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            torch.testing.assert_close(c2ot_noise(same, target, noise, 100.), target)
            torch.testing.assert_close(c2ot_noise(different, target, noise, 100.), noise)
        torch.testing.assert_close(noise.flatten(), torch.tensor([2., 0., 1.]))
        torch.testing.assert_close(target.flatten(), torch.tensor([0., 1., 2.]))

    def test_train_only_and_paired_velocity(self):
        args = dict(dim=16, depth=2, num_heads=2, memory_layers=[1], memory_dim=8,
                    latent_size=4, window_size=2, shift_size=1, sample_steps=1, fm_sigma=0.01)
        model = MeTLFM(dict(args, c2ot_weight=576.), dict(in_frames=6))
        baseline = MeTLFM(args, dict(in_frames=6))
        baseline.load_state_dict(model.state_dict(), strict=True)
        past = torch.randn(3, 6, 4, 4, 4)
        future = torch.randn(3, 1, 4, 4, 4)
        batch = past, future
        target = future[:, 0]
        with (patch("met_lfm.model.c2ot_noise", return_value=target) as match,
              patch.object(model, "log"), patch.object(model.velocity, "forward",
              wraps=model.velocity.forward) as forward):
            torch.manual_seed(7)
            loss = model.training_step(batch, 0)
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
            self.assertGreater(model.velocity.velocity_head[-1].weight.grad.norm().item(), 0)
            match.assert_called_once()
            h, y, noise, weight = match.call_args.args
            self.assertIs(h, past)
            torch.testing.assert_close(y, target)
            self.assertEqual(weight, 576.)
            torch.manual_seed(7)
            torch.testing.assert_close(torch.randn_like(y), noise)
            torch.rand(3)
            torch.testing.assert_close(forward.call_args.args[1], target + 0.01 * torch.randn_like(y))
            pred = model.velocity(*forward.call_args.args)
            torch.testing.assert_close(loss, pred.square().mean())
            model.training_step((past[:1], future[:1]), 1)
            torch.manual_seed(91)
            val = model.validation_step(batch, 0)
            torch.manual_seed(91)
            torch.testing.assert_close(val, baseline._flow_loss(batch, baseline.ema))
            model.forecast_latents(past, 2)
            match.assert_called_once()
        with self.assertRaisesRegex(ValueError, "c2ot_weight"):
            model.on_load_checkpoint({"hyper_parameters": {"model_args": args}})
        model.on_load_checkpoint({"hyper_parameters": {"model_args": dict(args, c2ot_weight=576.)}})

    def test_jobs_and_training_control(self):
        cfg, ref = (production_config(CONFIGS / f"{name}.yaml") for name in (RUN, BASE))
        self.assertEqual(cfg["model_args"], dict(ref["model_args"], c2ot_weight=576.))
        self.assertEqual(cfg["data_args"], ref["data_args"])
        self.assertEqual(cfg["train_args"], dict(ref["train_args"],
                         output_dir=ref["train_args"]["output_dir"].replace(BASE, RUN)))
        check_pair(load_config(CONFIGS / "eval_met_sevir_768_swin_in6_h100_1gpu.yaml"), cfg)
        for name, cards in ((RUN, 2), ("eval_met_sevir_768_swin_in6_c2ot_h100_1gpu", 1)):
            job = yaml.safe_load((CONFIGS / f"k8s_{name}.yaml").read_text(encoding="utf8"))
            container = job["spec"]["template"]["spec"]["containers"][0]
            self.assertEqual(container["resources"]["limits"]["nvidia.com/vgpu"], str(cards))
            self.assertIn(f"configs/{RUN}.yaml", str(container))
            if cards == 1:
                for group in (BASE, RUN):
                    self.assertIn(f"runs/{group}/checkpoints/best.ckpt", container["args"][0])
