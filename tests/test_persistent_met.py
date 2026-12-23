import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import yaml

from met_lfm.data import build_dataset, build_train_dataset
from scripts.h20.train768 import (
    N_TRAIN_12, PlanMeT, WindowBatches, accumulation, expected_params, production_config,
)


class PersistentMeTTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.model = PlanMeT(
            dict(persistent_memory=True, dim=16, depth=6, memory_layers=[2, 4], memory_dim=8,
                 num_heads=2, latent_size=8, window_size=2, shift_size=1, sample_steps=2),
            dict(in_frames=6, out_frames=1),
        )
        self.history = torch.randn(2, 6, 4, 8, 8)
        self.future = torch.randn(2, 12, 4, 8, 8)
        # Nonzero readouts ensure that a state ordering error changes the prediction.
        for memory in self.model.velocity.memory.values():
            torch.nn.init.normal_(memory.readout.weight, std=0.1)

    @torch.no_grad()
    def test_batched_predictions_equal_causal_stream(self):
        net = self.model.eval().velocity
        clean = torch.cat((self.history, self.future[:, :-1]), 1)
        noisy, times = torch.randn_like(clean), torch.rand(2, 17)
        predicted = net.predict_transitions(clean, noisy.flatten(0, 1), times.flatten()).reshape_as(clean)
        prefix = None
        for i in range(17):
            prefix = net.advance_memory(clean[:, i], prefix)
            if i == 5:
                torch.testing.assert_close(prefix, net.encode_history(self.history))
            expected = net.predict_velocity(noisy[:, i], times[:, i], prefix)
            torch.testing.assert_close(predicted[:, i], expected)
        clean[:, 6:] += 10
        other = net.predict_transitions(clean, noisy.flatten(0, 1), times.flatten()).reshape_as(clean)
        torch.testing.assert_close(predicted[:, :6], other[:, :6])
        self.assertFalse(torch.allclose(predicted[:, 6:], other[:, 6:]))

    def test_shifted_targets_and_gradients(self):
        net = self.model.velocity
        with patch.object(self.model, "_flow_step", wraps=self.model._flow_step) as fm:
            loss = self.model._flow_loss((self.history, self.future), net, train_aux=True)
        clean, targets, _ = fm.call_args.args
        sequence = torch.cat((self.history, self.future), 1)
        torch.testing.assert_close(clean, sequence[:, :-1])
        torch.testing.assert_close(targets, sequence[:, 1:].flatten(0, 1))
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        for name, p in net.named_parameters():
            self.assertTrue(p.grad is not None and p.grad.isfinite().all(), name)
        for memory in net.memory.values():
            self.assertGreater(memory.gru.weight_hh_l0.grad.abs().sum().item(), 0)

    @torch.no_grad()
    def test_rollout_only_commits_completed_samples(self):
        model = self.model.eval()
        net = model.ema
        with (patch.object(net, "encode_history", wraps=net.encode_history) as encode,
              patch.object(net, "advance_memory", wraps=net.advance_memory) as advance,
              patch.object(net, "predict_velocity", wraps=net.predict_velocity) as predict):
            forecast = model.forecast_latents(self.history, 12)
            self.assertEqual((encode.call_count, advance.call_count, predict.call_count), (1, 11, 24))
            for k in range(12):
                self.assertIs(predict.call_args_list[2*k].args[2], predict.call_args_list[2*k+1].args[2])
                if k < 11:
                    torch.testing.assert_close(advance.call_args_list[k].args[0], forecast[:, k])
        with patch.object(net, "advance_memory", wraps=net.advance_memory) as advance:
            torch.manual_seed(11)
            model.rollout_vpred(self.history, self.future)
            committed = [call.args[0] for call in advance.call_args_list]
            self.assertEqual(len(committed), 11)
            advance.reset_mock()
            torch.manual_seed(11)
            model.rollout_vpred(self.history, self.future + 10)
            torch.testing.assert_close(committed, [call.args[0] for call in advance.call_args_list])

    def test_w3s6_targets_and_gradient_boundary(self):
        model = PlanMeT(dict(self.model.hparams.model_args, patch_size=1),
                        dict(in_frames=6, memory_warmup_steps=3, supervised_steps=6))
        net = model.eval().velocity
        for memory in net.memory.values():
            torch.nn.init.normal_(memory.readout.weight, std=0.1)
        inputs = self.history[:, :4].clone().requires_grad_()
        targets = self.future[:, :6]
        with patch.object(model, "_flow_step", wraps=model._flow_step) as fm:
            loss = model._flow_loss((inputs, targets), net, train_aux=True)
        clean, truth, predict = fm.call_args.args
        torch.testing.assert_close(clean, torch.cat((inputs, targets[:, :-1]), 1))
        torch.testing.assert_close(truth, targets.flatten(0, 1))
        noisy, times = torch.randn_like(truth), torch.rand(len(truth))
        pred = predict(clean, noisy, times).view_as(targets)
        with torch.no_grad():
            prefix = None
            for i in range(9):
                prefix = net.advance_memory(clean[:, i], prefix)
                if i >= 3:
                    k = i - 3
                    expected = net.predict_velocity(noisy[k::6], times[k::6], prefix)
                    torch.testing.assert_close(pred[:, k], expected)
        grad = torch.autograd.grad(pred[:, -1].sum(), inputs)[0]
        self.assertEqual(grad[:, :3].count_nonzero().item(), 0)
        self.assertGreater(grad[:, 3].abs().sum().item(), 0)
        loss.backward()
        self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in net.parameters()))

    def test_w3s6_validation_matches_training_objective(self):
        model = PlanMeT(dict(self.model.hparams.model_args, patch_size=1),
                        dict(in_frames=6, memory_warmup_steps=3, supervised_steps=6)).eval()
        batch = self.history[:, :4], self.future[:, :6]
        with torch.no_grad():
            for memory in model.velocity.memory.values():
                torch.nn.init.normal_(memory.readout.weight, std=0.1)
            model.ema.load_state_dict(model.velocity.state_dict())
            torch.manual_seed(41)
            expected = model._flow_loss(batch, model.velocity, train_aux=True)
            model.on_validation_epoch_start()
            torch.manual_seed(41)
            with (patch.object(model, "_batch_seed"),
                  patch.object(model, "rollout_vpred", side_effect=AssertionError("unexpected rollout")),
                  patch.object(model.ema, "predict_transitions", wraps=model.ema.predict_transitions) as predict):
                model.validation_step(batch, 0)
            predict.assert_called_once()
            self.assertEqual(predict.call_args.kwargs["warmup_steps"], 3)
            self.assertEqual(model.va_stats[1].item(), len(self.history))
            torch.testing.assert_close((model.va_stats[0] / model.va_stats[1]).float(), expected)

    def test_w3s6_train_and_validation_windows(self):
        data = dict(in_frames=6, out_frames=1, window_start_offset=7,
                    memory_warmup_steps=3, supervised_steps=6)
        cfg = dict(model_args=dict(persistent_memory=True), data_args=data)
        with patch("met_lfm.data.SEVIRDataset") as dataset:
            build_train_dataset(cfg)
            build_dataset(data, "val", latents=True)
            for call, split in zip(dataset.call_args_list, ("train", "val"), strict=True):
                self.assertEqual(call.args, (dict(data, in_frames=4, window_start_offset=9), split))
                self.assertEqual(call.kwargs, dict(latents=True, forecast_frames=6))
            self.assertEqual((data["in_frames"], data["window_start_offset"]), (6, 7))
            build_dataset(data, "val", latents=True, forecast_frames=12)
            dataset.assert_called_with(data, "val", latents=True, forecast_frames=12)

    def test_w3s6_h100_plan(self):
        root = Path(__file__).resolve().parents[1] / "configs"
        name = "met_sevir_768_swin_in6_ps1_persistent_w3s6_h100_2gpu"
        cfg = production_config(root / f"{name}.yaml")
        with torch.device("meta"):
            model = PlanMeT(cfg["model_args"], cfg["data_args"])
        self.assertEqual(sum(p.numel() for p in model.velocity.parameters()), expected_params(cfg))
        self.assertEqual((model.velocity.patch_grid, model.memory_warmup_steps, model.supervised_steps), (48, 3, 6))
        self.assertEqual(cfg["train_args"]["monitor_metric"], "val_loss")
        self.assertEqual(accumulation(2, cfg["train_args"]["batch_size"]), 102)
        job = yaml.safe_load((root / f"k8s_{name}.yaml").read_text(encoding="utf-8"))
        container = job["spec"]["template"]["spec"]["containers"][0]
        self.assertEqual(container["env"][0]["value"], f"configs/{name}.yaml")
        self.assertEqual(container["resources"]["limits"]["nvidia.com/vgpu"], "2")

    def test_d512_w3s6_h100_jobs(self):
        root = Path(__file__).resolve().parents[1] / "configs"
        name = "met_sevir_512_h768_gru4_ps1_persistent_w3s6_h100_2gpu"
        cfg = production_config(root / f"{name}.yaml")
        t = cfg["train_args"]
        with torch.device("meta"):
            model = PlanMeT(cfg["model_args"], cfg["data_args"])
        self.assertEqual((model.velocity.dim, model.velocity.memory_layers), (512, (3, 6, 9, 12)))
        self.assertEqual((model.velocity.patch_grid, model.memory_warmup_steps, model.supervised_steps), (48, 3, 6))
        self.assertEqual(sum(p.numel() for p in model.velocity.parameters()), expected_params(cfg))
        self.assertEqual(expected_params(cfg), 71_854_596)
        self.assertEqual((t["monitor_metric"], t["cuda_memory_fraction"]), ("val_loss", 0.95))
        self.assertEqual((t["batch_size"], t["val_batch_size"]), (6, 6))
        self.assertEqual(accumulation(2, t["batch_size"]), 34)
        for count in (48929, 13165, 3 * 408, 408):
            ranks = [WindowBatches(range(count), i, 2, 42, False, 6) for i in range(2)]
            batches = [batch for pair in zip(*ranks, strict=True) for batch in pair]
            self.assertEqual([i for batch in batches for i in batch], list(range(count)))
            self.assertTrue(all(0 < len(batch) <= 6 for batch in batches))
            self.assertEqual(sum(map(len, batches[:68])), 408)

        for prefix, action in (("", "start"), ("probe_", "probe")):
            job = yaml.safe_load((root / f"k8s_{prefix}{name}.yaml").read_text(encoding="utf-8"))
            self.assertEqual(job["metadata"]["name"], (prefix + name).replace("_", "-"))
            container = job["spec"]["template"]["spec"]["containers"][0]
            for key in ("requests", "limits"):
                self.assertEqual(container["resources"][key]["nvidia.com/vgpu"], "2")
            self.assertEqual(container["env"][0]["value"], f"configs/{name}.yaml")
            command = container["args"][0].strip()
            self.assertTrue(command.endswith(f'"$launcher" {action}'))
            self.assertEqual("runs/probes/" in command, action == "probe")

    def test_production_plan(self):
        root = Path(__file__).resolve().parents[1]
        name = "met_sevir_768_swin_in6_persistent_h100_2gpu"
        cfg = production_config(root / "configs" / f"{name}.yaml")
        with torch.device("meta"):
            model = PlanMeT(cfg["model_args"], cfg["data_args"])
        self.assertEqual(sum(p.numel() for p in model.velocity.parameters()), expected_params(cfg))
        self.assertEqual(accumulation(2, 4), 51)
        batches = [batch for rank in range(2)
                   for batch in WindowBatches(range(N_TRAIN_12), rank, 2, 42, False, 4)]
        self.assertLessEqual(max(map(len, batches)), 4)
        self.assertEqual(sorted(i for batch in batches for i in batch), list(range(N_TRAIN_12)))
        for job in [name, "eval_" + name]:
            spec = yaml.safe_load((root / "configs" / f"k8s_{job}.yaml").read_text(encoding="utf-8"))
            container = spec["spec"]["template"]["spec"]["containers"][0]
            self.assertEqual(container["resources"]["limits"]["nvidia.com/vgpu"], "2")
            self.assertIn(f"configs/{name}.yaml", str(container))
            if job.startswith("eval_"):
                self.assertIn("--parallel-members", container["args"][0])
        with self.assertRaisesRegex(ValueError, "persistent_memory"):
            self.model.on_load_checkpoint({"hyper_parameters": {
                "model_args": dict(self.model.hparams.model_args, persistent_memory=False)}})
