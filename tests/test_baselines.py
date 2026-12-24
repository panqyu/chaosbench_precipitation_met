import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import yaml
from torch.utils.data import TensorDataset

import eval as evaluator
from met_lfm.baselines import PIXEL_MODELS, PixelForecast, pixel_training_data
from met_lfm.config import load_config
from scripts.compare_baselines import comparison


CONFIGS = Path(__file__).resolve().parents[1] / "configs"


class BaselineTests(unittest.TestCase):
    def test_matching_forecast_protocol(self):
        ref = load_config(CONFIGS / "met_sevir_512_h768_gru4_ps1_persistent_w3s6_h100_2gpu.yaml")
        for name in PIXEL_MODELS:
            cfg = load_config(CONFIGS / f"baseline_{name}_in6.yaml")
            self.assertEqual(cfg["model_args"]["backbone"], name)
            data, options = cfg["data_args"], cfg["eval_args"]
            for key in ("zarr_root", "event_timestamps_path", "vil_missing_path", "vil_missing_threshold",
                        "event_type", "date_train_before", "date_val_before", "in_frames",
                        "window_start_offset", "stride"):
                self.assertEqual(data[key], ref["data_args"][key], key)
            for key in ("split", "rollout", "limit_events", "batch_size", "seed"):
                self.assertEqual(options[key], ref["eval_args"][key], key)
            self.assertEqual(data["out_frames"], options["rollout"])
            self.assertEqual(options["members"], 1)
            self.assertNotIn("supervised_steps", data)
            self.assertFalse(data.get("include_val_test_in_train"))

    def test_pixel_loader_follows_latent_ids_and_raw_indices(self):
        data = {"in_frames": 6, "out_frames": 12, "vil_missing_threshold": 0.01}
        raw = SimpleNamespace(windows=[("storm", "A", 7, 7), ("random", "A", 3, 7), ("storm", "B", 1, 7)])
        ref = SimpleNamespace(windows=[("random", "A", 4, 7), ("storm", "A", 5, 7)], num_events=2)
        with patch("met_lfm.baselines.build_dataset", side_effect=[ref, raw]):
            result = pixel_training_data(data, "train")
        self.assertEqual(result.windows, [("random", "A", 3, 7), ("storm", "A", 7, 7)])
        self.assertEqual(data["vil_missing_threshold"], 0.01)

    def test_convlstm_single_member_no_ae(self):
        path = CONFIGS / "baseline_convlstm_2015_in6.yaml"
        cfg = load_config(path)
        cfg["eval_args"].update(num_workers=0, device="cpu")
        history = torch.zeros(1, 6, 1, 16, 16)
        history[:, -1] = 1
        dataset = TensorDataset(history, torch.zeros(1, 12, 1, 16, 16))
        dataset.windows = [("storm", "A", 0, 7)]
        with tempfile.TemporaryDirectory() as root, patch.object(evaluator, "load_config", return_value=cfg), \
                patch.object(evaluator, "build_dataset", return_value=dataset), \
                patch.object(evaluator, "load_autoencoder") as load, \
                patch.object(sys, "argv", ["eval.py", "--config", str(path), "--output-dir", root,
                                           "--checkpoint", str(Path(root) / "model.ckpt")]):
            model = PixelForecast(cfg["model_args"], cfg["data_args"])
            torch.save({"state_dict": {k: torch.zeros_like(v) for k, v in model.state_dict().items()},
                        "hyper_parameters": dict(model.hparams)}, Path(root) / "model.ckpt")
            evaluator.main()
            load.assert_not_called()
            scores = json.loads((Path(root) / "metrics.json").read_text())
            self.assertEqual(scores["crps_mean"], 127.5)
            self.assertEqual(scores["mse_from_mean_mean"], 127.5 ** 2)
            self.assertEqual(scores["velocity_evals_per_member"], 0)
            self.assertEqual(scores["crps_method"], "deterministic_mae")
            path = Path(root) / "metrics.json"
            self.assertIn("convlstm_2015 | 1", comparison([path]))
            other = Path(root) / "other.json"
            other.write_text(json.dumps(dict(scores, window_digest="different")), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "window_digest"):
                comparison([path, other])
            cfg["eval_args"]["members"] = 4
            with self.assertRaisesRegex(ValueError, "deterministic"):
                evaluator.main()

    def test_original_convlstm(self):
        cfg = load_config(CONFIGS / "baseline_convlstm_2015_in6.yaml")
        model = PixelForecast(cfg["model_args"], cfg["data_args"])
        self.assertEqual(sum(p.numel() for p in model.parameters()), 896260)
        opt = model.configure_optimizers()
        self.assertIsInstance(opt, torch.optim.RMSprop)
        self.assertEqual((opt.defaults["lr"], opt.defaults["alpha"]), (0.001, 0.9))
        history = torch.rand(1, 6, 1, 16, 16, requires_grad=True)
        truth = torch.rand(1, 12, 1, 16, 16)
        logits = model.net(history)
        torch.testing.assert_close(model(history), logits.sigmoid())
        with patch.object(model, "log"):
            loss = model.training_step((history, truth), 0)
        torch.testing.assert_close(loss, torch.nn.functional.binary_cross_entropy_with_logits(logits, truth))
        loss.backward()
        self.assertGreater(history.grad[:, 0].abs().sum().item(), 0)
        for cell in (*model.net.encoder, *model.net.forecaster):
            self.assertTrue((cell.peepholes.grad.abs().flatten(1).sum(1) > 0).all())

    def test_earthformer_selection(self):
        # A threshold tie counts as a hit, and leads are pooled before the ratio.
        model = PixelForecast({"backbone": "convlstm_2015"}, {"in_frames": 6, "out_frames": 12}, "val_csi")
        model.on_validation_epoch_start()
        model._update_csi(torch.tensor([16., 0.]) / 255, torch.tensor([16., 16.]) / 255)
        model._update_csi(torch.tensor([1.]), torch.tensor([0.]))
        with patch.object(model, "all_gather", side_effect=lambda counts: counts), patch.object(model, "log") as log:
            model.on_validation_epoch_end()
        self.assertEqual(log.call_args.args[0], "val_csi")
        self.assertAlmostEqual(log.call_args.args[1].item(), 1 / (3.0001 * 6))
        model.on_validation_epoch_start()
        self.assertEqual(model.csi_counts.sum().item(), 0)

    def test_in6_h100_jobs(self):
        for job, name, batch, effective in (("convlstm_ed", "convlstm_2015", 32, 32),
                                             ("simvp", "simvp", 8, 16),
                                             ("earthformer", "earthformer", 16, 32)):
            path = CONFIGS / f"k8s_baseline_{job}_in6_h100_1gpu.yaml"
            spec = yaml.safe_load(path.read_text(encoding="utf8"))
            container = spec["spec"]["template"]["spec"]["containers"][0]
            self.assertEqual(container["args"][1:], ["train.py", "--config", f"configs/baseline_{name}_in6.yaml"])
            config = load_config(CONFIGS.parent / container["args"][-1])
            t = config["train_args"]
            self.assertEqual(config["model_args"]["backbone"], name)
            self.assertEqual(t["batch_size"], batch)
            self.assertEqual(t["batch_size"] * t["accumulate_grad_batches"], effective)
            self.assertIn("runs/" + Path(t["output_dir"]).name, container["args"][0])
            self.assertTrue(t["log_cuda_memory"])
            if name == "simvp":
                self.assertEqual(config["model_args"]["simvp_args"], dict(hid_S=64, hid_T=256, N_S=4, N_T=8))
            if name == "earthformer":
                self.assertEqual(t["monitor_metric"], "val_csi")
