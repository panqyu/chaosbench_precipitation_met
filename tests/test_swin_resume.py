"""Real Lightning restore with a tiny Swin and no SEVIR or GPU dependency."""
import json
import tempfile
import unittest
from pathlib import Path

import lightning.pytorch as pl
import torch
from lightning.pytorch.callbacks import EarlyStopping
from torch.utils.data import DataLoader, TensorDataset

from scripts.h20.train768 import PlanMeT, Storage, latest, production_config, signature_for


class SwinResumeTest(unittest.TestCase):
    def test_restore_and_continue(self):
        template = Path(__file__).resolve().parents[1] / "configs/met_sevir_768_swin.yaml"
        cfg = production_config(template)
        m, t = cfg["model_args"], cfg["train_args"]
        m.update(dim=8, depth=2, num_heads=2, memory_layers=[1], memory_dim=4, latent_size=16)
        cfg["data_args"]["in_frames"] = 2
        data = TensorDataset(torch.randn(16, 2, 4, 16, 16), torch.randn(16, 1, 4, 16, 16))
        loader = DataLoader(data, batch_size=1)

        def fit(out, pause):
            (out / "checkpoints").mkdir(parents=True, exist_ok=True)
            model = PlanMeT(m, cfg["data_args"])
            model.n_train = model.n_val = len(data)
            sig = signature_for(cfg, sum(p.numel() for p in model.velocity.parameters()), len(data), len(data))
            source, _ = latest(out, sig)
            early = EarlyStopping(monitor="val_loss", patience=32, check_on_train_epoch_end=True)
            save = Storage(out, t, sig, early, pause_epoch=pause)
            trainer = pl.Trainer(accelerator="cpu", devices=1, max_epochs=4, callbacks=[early, save],
                                 accumulate_grad_batches=16, num_sanity_val_steps=0, logger=False,
                                 enable_model_summary=False, enable_progress_bar=False)
            trainer.fit(model, loader, loader, ckpt_path=source, weights_only=False)
            return torch.load(out / "checkpoints/last.ckpt", map_location="cpu", weights_only=False)

        with tempfile.TemporaryDirectory() as tmp:
            old, new = Path(tmp) / "old", Path(tmp) / "new"
            del m["drop_path_rate"]
            m["weight_decay"] = 1e-4
            baseline = fit(old, 1)
            self.assertEqual(baseline["optimizer_states"][0]["param_groups"][0]["weight_decay"], 1e-4)
            src = old / "checkpoints/best.ckpt"
            broken = old / "checkpoints/last.ckpt"
            broken.write_bytes(b"corrupt")
            # Simulate a run already stopped for lack of improvement.
            early = next(v for k, v in baseline["callbacks"].items() if k.startswith("EarlyStopping"))
            early["wait_count"] = 32
            baseline["h20"].update(wait_count=32, reason="early_stop")
            torch.save(baseline, src)
            before = src.read_bytes()
            t["swin_resume_checkpoint"] = str(src)
            m.update(drop_path_rate=0.2, weight_decay=0.01)
            ck = fit(new, 2)
            self.assertEqual(src.read_bytes(), before)
            self.assertEqual(ck["global_step"], 2)
            self.assertEqual(ck["optimizer_states"][0]["param_groups"][0]["weight_decay"], 0.01)
            self.assertEqual(ck["hyper_parameters"]["model_args"]["drop_path_rate"], 0.2)
            sig = ck["h20"]["signature"]
            with self.assertRaisesRegex(ValueError, "best.ckpt"):
                latest(Path(tmp) / "bad", dict(sig, swin_resume_checkpoint=str(broken)))
            with self.assertRaisesRegex(RuntimeError, "signature"):
                latest(Path(tmp) / "bad", dict(sig, seed=43))
            self.assertEqual(fit(new, 3)["global_step"], 3)
            events = [json.loads(row) for row in (new / "events.jsonl").read_text().splitlines()]
            self.assertEqual([r["global_step"] for r in events if r["event"] == "swin_resume"], [1, 2])
            self.assertEqual((events[0]["previous_wait"], events[0]["wait_count"]), (32, 0))
            self.assertEqual(events[0]["best_val"], baseline["h20"]["best_val"])
