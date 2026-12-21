"""The six-frame ablation must predict exactly the original SEVIR targets."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import yaml

from met_lfm.data import build_dataset
from scripts.h20.train768 import PARAMS_BY_HISTORY, PlanMeT, accumulation, production_config

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
NAME = "met_sevir_768_swin_in6_h100_2gpu"
PROGRESSIVE = "met_sevir_768_progressive_swin_in6_h100_2gpu"


class SwinHistoryTest(unittest.TestCase):
    def test_h100_plan(self):
        ref = production_config(CONFIGS / "met_sevir_768_swin.yaml")
        cfg = production_config(CONFIGS / f"{NAME}.yaml")
        for section, keys in (("model_args", {"vae_checkpoint_path"}),
                              ("data_args", {"zarr_root", "in_frames", "window_start_offset"}),
                              ("train_args", {"output_dir", "devices"}),
                              ("eval_args", {"output_dir"})):
            self.assertEqual({k: v for k, v in cfg[section].items() if k not in keys},
                             {k: v for k, v in ref[section].items() if k not in keys})
        self.assertEqual(cfg["train_args"]["devices"], 2)
        self.assertEqual(accumulation(2), 8)
        with torch.device("meta"):
            model = PlanMeT(cfg["model_args"], cfg["data_args"])
        self.assertEqual(model.in_frames, 6)
        self.assertEqual(sum(p.numel() for p in model.parameters() if p.requires_grad), PARAMS_BY_HISTORY[6])
        job = yaml.safe_load((CONFIGS / f"k8s_{NAME}.yaml").read_text(encoding="utf8"))
        container = job["spec"]["template"]["spec"]["containers"][0]
        self.assertEqual(container["env"][0]["value"], f"configs/{NAME}.yaml")
        self.assertEqual(container["resources"]["limits"]["nvidia.com/vgpu"], "2")
        self.assertEqual(Path(container["workingDir"]).resolve(), Path(cfg["train_args"]["output_dir"]) / "code")

    def test_progressive_plan(self):
        cfg = production_config(CONFIGS / f"{PROGRESSIVE}.yaml")
        ref = production_config(CONFIGS / f"{NAME}.yaml")
        ref["model_args"].update(window_size=[6, 8, 12], shift_size=[3, 4, 6])
        for section in ("train_args", "eval_args"):
            ref[section]["output_dir"] = ref[section]["output_dir"].replace(NAME, PROGRESSIVE)
        self.assertEqual(cfg, ref)
        job = (CONFIGS / f"k8s_{PROGRESSIVE}.yaml").read_text(encoding="utf8")
        old = (CONFIGS / f"k8s_{NAME}.yaml").read_text(encoding="utf8")
        expected = old.replace(NAME, PROGRESSIVE).replace(NAME.replace("_", "-"), PROGRESSIVE.replace("_", "-"))
        self.assertEqual(yaml.safe_load(job), yaml.safe_load(expected))

        with torch.device("meta"):
            model = PlanMeT(cfg["model_args"], cfg["data_args"])
        self.assertEqual(sum(p.numel() for p in model.parameters() if p.requires_grad), PARAMS_BY_HISTORY[6])
        for net in (model.velocity, model.ema):
            self.assertEqual(net.memory_layers, (6, 12))
            self.assertEqual([b.window_size for b in net.blocks], [6] * 6 + [8] * 6 + [12] * 6)
            self.assertEqual([b.shift_size for b in net.blocks], [0, 3] * 3 + [0, 4] * 3 + [0, 6] * 3)

    def test_progressive_training_and_forecast(self):
        cfg = production_config(CONFIGS / f"{PROGRESSIVE}.yaml")
        args = dict(cfg["model_args"], dim=16, num_heads=2, memory_dim=8)
        model = PlanMeT(args, cfg["data_args"])
        history = torch.randn(1, 6, 4, 48, 48)
        future = torch.randn(1, 1, 4, 48, 48)
        loss = model._flow_loss((history, future), model.velocity, train_aux=True)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        for name, param in model.velocity.named_parameters():
            self.assertTrue(param.grad is not None and param.grad.isfinite().all(), name)
        pred = model.eval().forecast_latents(history, n_frames=2, steps=2)
        self.assertEqual(pred.shape, (1, 2, 4, 48, 48))
        self.assertTrue(pred.isfinite().all())
        with self.assertRaisesRegex(ValueError, "window_size"):
            model.on_load_checkpoint({"hyper_parameters": {"model_args": dict(args, window_size=8, shift_size=4)}})

    def test_invalid_progressive_windows(self):
        cfg = production_config(CONFIGS / f"{PROGRESSIVE}.yaml")
        for windows, shifts in (([6, 8], [3, 4]), ([6, 8, 12], 4), ([6, 5, 12], [3, 2, 6]),
                                ([6, 8, 12], [3, 4, 12])):
            with self.subTest(windows=windows, shifts=shifts), self.assertRaises(ValueError):
                PlanMeT(dict(cfg["model_args"], window_size=windows, shift_size=shifts), cfg["data_args"])

    def test_same_targets(self):
        cfg = production_config(CONFIGS / f"{NAME}.yaml")
        with tempfile.TemporaryDirectory() as tmp:
            ids = Path(tmp) / "times.json"
            ids.write_text(json.dumps({kind: {"A": "2018-01-01"} for kind in ("storm", "random")}))
            data = dict(cfg["data_args"], event_timestamps_path=str(ids), vil_missing_threshold=1.0)
            for latents, leads in [(True, 1), (False, 12)]:
                t = np.arange(49)
                frames = (np.broadcast_to(t[None, :, None, None, None], (1, 49, 4, 48, 48))
                          if latents else np.broadcast_to(t, (1, 384, 384, 49)))
                with patch("zarr.open", side_effect=lambda p, mode: frames if p.endswith("data.zarr") else np.array(["A"])):
                    old = build_dataset(dict(data, in_frames=13, window_start_offset=0), "train",
                                        latents=latents, forecast_frames=leads)
                    new = build_dataset(data, "train", latents=latents, forecast_frames=leads)
                self.assertEqual(len(old), len(new))
                self.assertGreater(len(new), 0)
                for i in range(len(new)):
                    x, y = old[i]
                    x6, y6 = new[i]
                    np.testing.assert_array_equal(x6, x[-6:])
                    np.testing.assert_array_equal(y6, y)
