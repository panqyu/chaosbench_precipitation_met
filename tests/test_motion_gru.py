"""Motion-aware Swin IN6 control, causal hidden-state alignment and gradient checks."""
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import yaml

from met_lfm.model import MotionAwareTokenMemory, TokenMemory
from scripts.h20.train768 import PlanMeT, expected_params, production_config

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
BASE = "met_sevir_768_swin_in6_h100_2gpu"
RUN = "met_sevir_768_swin_in6_motion_gru_h100_2gpu"


class MotionGRUTest(unittest.TestCase):
    def test_single_step_control_and_job(self):
        cfg, ref = (production_config(CONFIGS / f"{name}.yaml") for name in (RUN, BASE))
        ref["model_args"]["motion_aware_gru"] = True
        for section in ("train_args", "eval_args"):
            ref[section]["output_dir"] = ref[section]["output_dir"].replace(BASE, RUN)
        self.assertEqual(cfg, ref)
        with torch.device("meta"):
            model = PlanMeT(cfg["model_args"], cfg["data_args"])
        self.assertEqual(sum(p.numel() for p in model.velocity.parameters()), expected_params(cfg))
        for net in (model.velocity, model.ema):
            self.assertEqual(list(net.memory), ["6", "12"])
            for layer in net.memory.values():
                self.assertIsInstance(layer, MotionAwareTokenMemory)
            self.assertIsNot(net.memory["6"].offset, net.memory["12"].offset)
        job = yaml.safe_load((CONFIGS / f"k8s_{RUN}.yaml").read_text(encoding="utf8"))
        pod = job["spec"]["template"]["spec"]["containers"][0]
        self.assertEqual(pod["env"][0]["value"], f"configs/{RUN}.yaml")
        self.assertEqual(pod["resources"]["limits"]["nvidia.com/vgpu"], "2")
        self.assertEqual(pod["resources"]["requests"], pod["resources"]["limits"])
        self.assertIn(f'run_dir={pod["workingDir"]}/runs/{RUN}', pod["args"][0])
        self.assertIn("scripts/h20/run768.sh", pod["args"][0])

    @torch.no_grad()
    def test_identity_and_gated_sampling(self):
        memory = MotionAwareTokenMemory(4, 2, grid=4)
        plain = TokenMemory(4, 2)
        memory.readout.weight.normal_()
        plain.load_state_dict({k: v for k, v in memory.state_dict().items() if k in plain.state_dict()})
        x = torch.randn(2, 6, 16, 4)
        torch.testing.assert_close(memory(x, None), plain(x, None))

        # Sample one token right and one up. Borders clamp within each batch element.
        old = torch.arange(64, dtype=torch.float32).view(2, 4, 4, 2)
        state = old.reshape(1, 32, 2)
        memory.offset[-1].bias.copy_(torch.tensor([0.5, -0.5]).atanh())
        memory.gate.weight.zero_()
        memory.gate.bias.fill_(torch.logit(torch.tensor(0.25)))
        shifted = old[:, [0, 0, 1, 2]][:, :, [1, 2, 3, 3]]
        actual = memory._fuse(torch.zeros(32, 4), state)
        torch.testing.assert_close(actual.view_as(old), 0.75 * old + 0.25 * shifted)

    def test_tiny_offset_keeps_gate_gradient_with_half_state(self):
        memory = MotionAwareTokenMemory(4, 32, grid=2)
        with torch.no_grad():
            memory.offset[-1].bias[0] = 0.0005
            memory.gate.weight.zero_()
            memory.gate.bias.zero_()
        state = torch.tensor([0., 1., 0., 1.], dtype=torch.float16).view(1, 4, 1).expand(1, 4, 32)
        out = memory._fuse(torch.zeros(4, 4), state)
        self.assertEqual(out.dtype, state.dtype)
        (out.float().sum() * 1e-5).backward()
        self.assertGreater(memory.gate.bias.grad.item(), 0)

    def test_both_layers_learn_and_target_reuses_prefix(self):
        cfg = production_config(CONFIGS / f"{RUN}.yaml")
        args = dict(cfg["model_args"], dim=16, memory_dim=8, num_heads=2, latent_size=8,
                    window_size=2, shift_size=1, drop_path_rate=0.)
        model = PlanMeT(args, cfg["data_args"])
        past, future = torch.randn(2, 6, 4, 8, 8), torch.randn(2, 1, 4, 8, 8)
        # Move beyond the initially zero readouts and offsets so both branches have gradients.
        with torch.no_grad():
            for layer in model.velocity.memory.values():
                layer.readout.weight.normal_(std=0.1)
                layer.offset[-1].bias.fill_(0.1)
        loss = model._flow_loss((past, future), model.velocity, train_aux=True)
        loss.backward()
        for name, param in model.velocity.named_parameters():
            self.assertTrue(param.grad is not None and param.grad.isfinite().all(), name)
        for layer in model.velocity.memory.values():
            self.assertGreater(layer.offset[-1].weight.grad.norm().item(), 0)
            self.assertGreater(layer.gate.weight.grad.norm().item(), 0)
        net = model.ema
        with (patch.object(net.memory["6"], "_fuse", wraps=net.memory["6"]._fuse) as first,
              patch.object(net.memory["12"], "_fuse", wraps=net.memory["12"]._fuse) as second):
            pred = model.eval().forecast_latents(past, n_frames=2, steps=3)
        self.assertEqual((first.call_count, second.call_count), (10, 10))
        self.assertEqual(pred.shape, (2, 2, 4, 8, 8))
        self.assertTrue(pred.isfinite().all())
        with self.assertRaisesRegex(ValueError, "motion_aware_gru"):
            model.on_load_checkpoint({"hyper_parameters": {"model_args": dict(args, motion_aware_gru=False)}})
