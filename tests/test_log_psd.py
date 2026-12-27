import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from met_lfm.config import load_config
from met_lfm.deterministic import DeterministicMeT, LogPSDLoss


CONFIG = Path(__file__).resolve().parents[1] / "configs/det_swin_met_w3s12_log_psd_h20_4gpu.yaml"


class LogPSDTest(unittest.TestCase):
    def test_reference_per_frame_channel_and_ring(self):
        f = np.fft.fftfreq(48) * 48
        radius = np.floor(np.hypot(np.rint(f[:, None]), np.rint(f)))
        x = np.random.default_rng(5).normal(size=(2, 3, 4, 48, 48)).astype("float32")
        power = abs(np.fft.fft2(x, norm="ortho")) ** 2
        reference = np.stack([power[..., radius == i].mean(-1) for i in range(24)], axis=-1)
        loss = LogPSDLoss(eps=0.01)
        pred = torch.from_numpy(x)
        torch.testing.assert_close(loss.log_spectrum(pred), torch.tensor(np.log(reference + 0.01)).float(),
                                   atol=2e-5, rtol=2e-5)
        self.assertEqual(loss(pred, pred), 0)
        self.assertLess(loss(pred.roll((4, -9), (-2, -1)), pred), 1e-9)
        self.assertAlmostEqual(LogPSDLoss()(pred / 2, pred).item(), math.log(0.25)**2, delta=0.005)
        self.assertGreater(loss(pred.flip((1, 2)), pred), 0)

    def test_zero_and_low_power_under_autocast(self):
        psd = LogPSDLoss(eps=0.01)
        for scale in (0.0, 1e-5, 1.0):
            x = (torch.randn(1, 2, 4, 48, 48) * scale).requires_grad_()
            with torch.autocast("cpu", dtype=torch.bfloat16):
                value = psd(x, torch.randn_like(x))
            self.assertEqual(value.dtype, torch.float32)
            value.backward()
            self.assertTrue(torch.isfinite(x.grad).all())
            if scale:
                self.assertGreater(x.grad.norm(), 0)
        with self.assertRaises(ValueError):
            LogPSDLoss(eps=0)

    def setUp(self):
        cfg = load_config(CONFIG)
        self.args, self.data = cfg["model_args"], cfg["data_args"]

    def model(self, **options):
        with patch("met_lfm.deterministic.DualScaleSwinMeT", return_value=torch.nn.Linear(1, 1)):
            return DeterministicMeT(dict(self.args, **options), self.data)

    def test_train_and_validation_targets(self):
        history = torch.randn(1, 4, 4, 48, 48)
        pred, truth = torch.randn(2, 1, 12, 4, 48, 48)
        mse = F.mse_loss(pred, truth)
        model = self.model()
        psd = model.log_psd(pred, truth)
        metrics = {}
        with patch.object(model, "log", side_effect=lambda key, value, **kw: metrics.update({key: value})):
            with patch.object(model.net, "forward", return_value=pred):
                loss = model.training_step((history, truth), 0)
            model.on_validation_epoch_start()
            with patch.object(model.ema, "forward", return_value=pred):
                model.validation_step((history, truth), 0)
        torch.testing.assert_close(loss, mse + self.args["log_psd_weight"] * psd)
        torch.testing.assert_close(metrics["val_loss"], mse)
        torch.testing.assert_close(metrics["val_log_psd"], psd)
        baseline = self.model(log_psd_weight=0)
        self.assertFalse(hasattr(baseline, "log_psd"))
        model.load_state_dict(baseline.state_dict(), strict=True)
        with patch.object(baseline, "log"), patch.object(baseline.net, "forward", return_value=pred):
            torch.testing.assert_close(baseline.training_step((history, truth), 0), mse)

    def test_warm_start_uses_only_ema_and_resume_checks_loss(self):
        source = self.model(log_psd_weight=0)
        source.ema.weight.fill_(7.0)
        ckpt = dict(state_dict=source.state_dict(), hyper_parameters=dict(source.hparams), epoch=159, global_step=24000)
        model = self.model()
        with self.assertRaisesRegex(ValueError, "warm_start_checkpoint"):
            model.on_load_checkpoint(ckpt)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "source.ckpt"
            torch.save(ckpt, path)
            model.warm_start_ema(path)
            torch.testing.assert_close(model.net.weight, source.ema.weight)
            torch.testing.assert_close(model.ema.weight, source.ema.weight)
            del ckpt["state_dict"]["ema.bias"]
            torch.save(ckpt, path)
            with self.assertRaises(RuntimeError):
                model.warm_start_ema(path)
