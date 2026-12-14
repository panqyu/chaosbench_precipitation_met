"""Final-lead MeT supervision on a tiny spatial grid, with the real 13 + 12 time window."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from met_lfm.config import rollout_schedule
from met_lfm.data import build_train_dataset
from met_lfm.model import MeTLFM
from scripts.h20.train768 import PlanMeT, production_config, targets


CONFIG = Path(__file__).resolve().parents[1] / "configs/met_sevir_768_stochastic_rollout.yaml"


class PushforwardTests(unittest.TestCase):
    def setUp(self):
        self.cfg = production_config(CONFIG)
        self.args = dict(self.cfg["model_args"], latent_size=4, dim=8, depth=2, num_heads=2,
                         memory_layers=[1], memory_dim=4, sample_steps=2)
        self.model = MeTLFM(self.args, self.cfg["data_args"])
        self.history = torch.randn(1, 13, 4, 4, 4)
        self.future = torch.randn(1, 12, 4, 4, 4)

    def test_fifty_epoch_plan(self):
        plan = self.cfg["train_args"]
        self.assertEqual(plan["max_epochs"], 50)
        self.assertGreaterEqual(plan["patience"], plan["max_epochs"])
        self.assertEqual(plan["milestones"], list(range(5, 51, 5)))
        for epoch in plan["milestones"]:
            self.assertIn(f"epoch_{epoch:03d}.ckpt", targets(epoch, False, epoch == 50, plan))

    def test_schedule_and_window(self):
        steps, probs = rollout_schedule(self.args)
        self.assertEqual(steps, (1, 2, 3, 4, 6, 9, 12))
        self.assertAlmostEqual(sum(k * p for k, p in zip(steps, probs)), 3)
        self.assertEqual(probs, (0.40, 0.20, 0.15, 0.10, 0.05, 0.05, 0.05))
        with patch("met_lfm.data.build_dataset") as build:
            build_train_dataset(self.cfg)
            self.assertEqual(build.call_args.kwargs["forecast_frames"], 12)
        for invalid in (dict(rollout_probs=[1]), dict(rollout_steps=[0, 1], rollout_probs=[0.5, 0.5]),
                        dict(rollout_probs=[0.2] * 7), dict(rollout_weight=0.25), dict(fourier_ap_weight=0.05),
                        dict(rollout_stop_gradient=False), dict(rollout_supervision="all")):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                rollout_schedule(dict(self.args, **invalid))

    def test_lead_is_shared_across_ranks_and_independent_of_fm_noise(self):
        model = PlanMeT(self.args, self.cfg["data_args"])
        def draw(rank, epoch):
            model._trainer = SimpleNamespace(world_size=4, global_rank=rank, current_epoch=epoch)
            model._batch_seed(5, False)
            state = torch.get_rng_state()
            leads = [model._sample_rollout(i) for i in range(100)]
            self.assertTrue(torch.equal(state, torch.get_rng_state()))
            return leads
        self.assertEqual(draw(0, 2), draw(3, 2))
        self.assertNotEqual(draw(0, 2), draw(0, 3))

    def test_one_step_matches_fm_and_validation_stays_single_step(self):
        m = self.model
        batch = (self.history, self.future[:, :1])
        with (patch.object(m, "log"), patch.object(m, "log_dict"), patch.object(m, "forecast_latents") as gen,
              patch.object(m, "_sample_rollout", return_value=1) as sample):
            torch.manual_seed(7)
            expected = m._flow_loss(batch, m.velocity)
            torch.manual_seed(7)
            torch.testing.assert_close(m.training_step((self.history, self.future), 13), expected)
            torch.manual_seed(7)
            torch.testing.assert_close(m.validation_step(batch, 0), expected)
            sample.assert_called_once_with(13)
            gen.assert_not_called()

    def test_last_lead_bf16_gradients_and_no_label_leakage(self):
        m = self.model
        with (torch.backends.mkldnn.flags(enabled=False), patch.object(m, "log"),
              patch.object(m, "log_dict") as log, patch.object(m, "_sample_rollout", return_value=12),
              patch.object(m, "forecast_latents", wraps=m.forecast_latents) as generate,
              patch.object(m, "_flow_step", wraps=m._flow_step) as step):
            torch.manual_seed(13)
            with torch.autocast("cpu", dtype=torch.bfloat16):
                loss = m.training_step((self.history, self.future), 0)
            generate.assert_called_once_with(self.history, n_frames=11, use_ema=False)
            self.assertEqual(step.call_count, 1)
            shifted, target, net = step.call_args.args
            self.assertIs(net, m.velocity)
            self.assertFalse(shifted.requires_grad)
            torch.testing.assert_close(shifted[:, :2], self.history[:, -2:])
            torch.testing.assert_close(target, self.future[:, 11])
            torch.testing.assert_close(loss, log.call_args.args[0]["train_fm_loss"])
            loss.backward()
            for name, param in m.velocity.named_parameters():
                self.assertIsNotNone(param.grad, name)
                self.assertTrue(torch.isfinite(param.grad).all(), name)
            changed = self.future.clone()
            changed[:, :11] = float("nan")
            torch.manual_seed(13)
            with torch.autocast("cpu", dtype=torch.bfloat16):
                torch.testing.assert_close(m.training_step((self.history, changed), 0), loss)

    def test_warm_start_loads_only_baseline_ema(self):
        m = self.model
        original = {"num_heads": 2}
        state = {"hyper_parameters": {"model_args": original}, "state_dict": m.state_dict()}
        with self.assertRaisesRegex(ValueError, "Resume"):
            m.on_load_checkpoint(state)
        m.on_load_checkpoint({"hyper_parameters": {"model_args": self.args}})
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "best.ckpt"
            with torch.no_grad():
                next(m.ema.parameters()).fill_(0.125)
            torch.save(state, path)
            m.load_baseline_ema(path, Path(tmp) / "new_run")
            self.assertTrue((next(m.velocity.parameters()) == 0.125).all())
            for online, ema in zip(m.velocity.parameters(), m.ema.parameters()):
                torch.testing.assert_close(online, ema)
            original["fourier_ap_weight"] = 0.05
            torch.save(state, path)
            with self.assertRaisesRegex(ValueError, "baseline"):
                m.load_baseline_ema(path, Path(tmp) / "new_run")
