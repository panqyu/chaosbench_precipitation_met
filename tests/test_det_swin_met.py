import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from met_lfm.config import load_config
from met_lfm.data import build_dataset, build_train_dataset
from met_lfm.deterministic import DeterministicMeT, DualScaleSwinMeT


class DeterministicMeTTest(unittest.TestCase):
    def test_h100_w3s12_job(self):
        root = Path(__file__).resolve().parents[1]
        cfg = load_config(root / "configs/det_swin_met_w3s12_h100_2gpu.yaml")
        train, data = cfg["train_args"], cfg["data_args"]
        self.assertEqual((train["devices"], train["batch_size"], train["accumulate_grad_batches"]), (2, 22, 9))
        self.assertEqual((data["memory_warmup_steps"], data["supervised_steps"]), (3, 12))
        self.assertEqual(data["in_frames"] + data["window_start_offset"], 13)
        self.assertEqual(cfg["eval_args"]["members"], 1)
        with torch.device("meta"):
            model = DeterministicMeT(cfg["model_args"], data)
        self.assertEqual(sum(p.numel() for p in model.parameters() if p.requires_grad), 49_612_420)

    def test_shared_validation_and_test_windows(self):
        root = Path(__file__).resolve().parents[1]
        cfg = load_config(root / "configs/det_swin_met_w3s12_h100_2gpu.yaml")
        data = cfg["data_args"]
        times = {"old": "2018-12-31", "spring": "2019-05-31", "boundary": "2019-06-01",
                 "dirty": "2019-06-02", "clean": "2019-06-03"}
        ratios = dict(old=0, spring=0.02, boundary=0.01, dirty=0.02, clean=0)
        with tempfile.TemporaryDirectory() as tmp:
            for key, values in (("event_timestamps_path", times), ("vil_missing_path", ratios)):
                path = Path(tmp) / f"{key}.json"
                path.write_text(json.dumps({"storm": values}), encoding="utf-8")
                data[key] = str(path)
            data["event_type"] = ["storm"]

            def store(path, mode):
                if path.endswith("ids.zarr"):
                    return np.array(list(times))
                shape = (49, 4, 48, 48) if "vil_latent" in path else (384, 384, 49)
                return np.broadcast_to(0, (len(times), *shape))

            with patch("zarr.open", side_effect=store):
                train = build_train_dataset(cfg)
                val = build_dataset(data, "val", latents=True)
                test = build_dataset(data, "test", latents=False, forecast_frames=cfg["eval_args"]["rollout"])
                self.assertEqual({w[1] for w in train.windows}, {"old", "spring"})
                self.assertEqual({w[1] for w in val.windows}, {"boundary", "clean"})
                self.assertEqual(val.windows, test.windows)
                self.assertEqual(val.windows, build_dataset(data, "test", latents=True).windows)
                with self.assertRaisesRegex(ValueError, "date_train_before"):
                    build_dataset(dict(data, share_val_test=False), "val", latents=True)

    @torch.no_grad()
    def test_teacher_forcing_and_rollout_match_streaming(self):
        net = DualScaleSwinMeT(grid=8).eval()
        x, y = torch.randn(2, 4, 4, 8, 8), torch.randn(2, 3, 4, 8, 8)
        torch.testing.assert_close(net(x, y), torch.cat((x[:, -1:], y[:, :-1]), dim=1))
        torch.testing.assert_close(net(x, n_frames=3), x[:, -1:].expand_as(y))
        # Activate both residual paths to make the check sensitive to state propagation.
        net.head[-1].weight.normal_(std=0.01)
        for memory in net.memory.values():
            memory.readout.weight.normal_(std=0.01)
        states = {}
        for frame in x[:, :-1].split(1, dim=1):
            _, states = net.forward_sequence(frame, states)
        self.assertEqual(states["3"].shape, (1, 2 * 8**2, 192))
        for key in ("6", "9", "12"):
            self.assertEqual(states[key].shape, (1, 2 * 4**2, 768))
        for target in (y, None):
            frame, running = x[:, -1:], states
            expected = []
            for i in range(3):
                pred, running = net.forward_sequence(frame, running)
                expected.append(pred)
                frame = pred if target is None else target[:, i:i + 1]
            torch.testing.assert_close(net(x, target, n_frames=3), torch.cat(expected, dim=1),
                                       rtol=2e-5, atol=2e-5)

    def test_warmup_and_memory_gradients(self):
        net = DualScaleSwinMeT(grid=8, drop_path=0)
        with torch.no_grad():
            net.head[-1].weight.normal_(std=0.01)
            for memory in net.memory.values():
                memory.readout.weight.normal_(std=0.01)
        x = torch.randn(1, 4, 4, 8, 8, requires_grad=True)
        y = torch.randn(1, 3, 4, 8, 8)
        (net(x, y) - y).square().mean().backward()
        self.assertEqual(x.grad[:, :-1].count_nonzero(), 0)
        self.assertGreater(x.grad[:, -1:].norm(), 0)
        for memory in net.memory.values():
            grad = memory.gru.weight_ih_l0.grad
            self.assertTrue(grad.isfinite().all())
            self.assertGreater(grad.norm(), 0)
