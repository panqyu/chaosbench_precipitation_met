"""Six-frame rollout, batch-size comparison and independent evaluation."""
from collections import Counter
import json
from pathlib import Path
import tempfile
import unittest

import lightning.pytorch as pl
from lightning.pytorch.callbacks import EarlyStopping
import torch
from torch.utils.data import DataLoader, TensorDataset
import yaml

from met_lfm.config import load_config
from scripts.h20.bench_swin_in6 import TIMED
from scripts.h20.train768 import (N_TRAIN_12, PlanMeT, Storage, WindowBatches, accumulation,
                                  latest, production_config, signature_for)


ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT / "configs"
BASE = "met_sevir_768_swin_in6_h100_2gpu"
RUN = "met_sevir_768_swin_in6_rollout_h100_2gpu"
EVAL = "eval_met_sevir_768_swin_in6_h100_1gpu"


class SixFrameRollout(unittest.TestCase):
    def setUp(self):
        self.cfg = production_config(CFG / f"{RUN}.yaml")

    def test_eval_and_jobs(self):
        baseline = production_config(CFG / f"{BASE}.yaml")
        ev = load_config(CFG / f"{EVAL}.yaml")
        self.assertEqual(ev["model_args"], baseline["model_args"])
        self.assertEqual(ev["data_args"], baseline["data_args"])
        self.assertEqual(ev["eval_args"]["split"], "test")
        self.assertEqual(ev["eval_args"]["limit_events"], 200)
        self.assertEqual(ev["eval_args"]["batch_size"], 32)
        self.assertEqual(ev["eval_args"]["num_workers"], 4)
        self.assertEqual(Path(ev["eval_args"]["output_dir"]).name, "test200_best_e251")
        self.assertTrue(ev["eval_args"]["use_ema"])
        for k in ["steps", "seed", "members", "rollout"]:
            self.assertEqual(ev["eval_args"][k], baseline["eval_args"][k])
        for name, cards in [(EVAL, 1), (RUN, 2), ("bench_" + RUN, 2)]:
            job = yaml.safe_load((CFG / f"k8s_{name}.yaml").read_text(encoding="utf8"))
            pod = job["spec"]["template"]["spec"]["containers"][0]
            self.assertEqual(pod["resources"]["requests"], pod["resources"]["limits"])
            self.assertEqual(pod["resources"]["limits"]["nvidia.com/vgpu"], str(cards))
            cmd = pod["args"][0]
            if cards == 1:
                self.assertIn(f"runs/{BASE}/checkpoints/best.ckpt", cmd)
                self.assertIn(f"--config configs/{EVAL}.yaml", cmd)
            else:
                self.assertEqual(pod["env"][0]["value"], f"configs/{RUN}.yaml")
                self.assertEqual("bench_swin_in6" in cmd, name.startswith("bench_"))
        train = self.cfg["train_args"]
        self.assertEqual(Path(train["warm_start_checkpoint"]), ROOT / "runs" / BASE / "checkpoints/best.ckpt")
        self.assertEqual(train["monitor_metric"], "val_rollout_mse")
        args = self.cfg["model_args"]
        self.assertEqual({k: TIMED.count(k)/len(TIMED) for k in set(TIMED)},
                         dict(zip(args["rollout_steps"], args["rollout_probs"])))

    def test_same_updates_and_tail(self):
        for size, steps in ((26, 8), (34, 6)):
            self.assertEqual(accumulation(2, size), steps)
            ranks = [WindowBatches(range(N_TRAIN_12), rank, 2, 42, True, size) for rank in range(2)]
            batches = list(zip(*ranks))
            self.assertEqual(len(batches), 114 * steps)
            self.assertEqual(len(ranks[0]), len(batches))
            self.assertEqual(Counter(len(b) for row in batches[:steps] for b in row),
                             {26: 8, 25: 8} if size == 26 else {34: 12})
            updates = [[i for pair in batches[j:j+steps] for b in pair for i in b]
                       for j in range(0, len(batches), steps)]
            self.assertEqual(list(map(len, updates)), [408] * 113 + [307])
            self.assertEqual(sorted(i for u in updates for i in u), list(range(N_TRAIN_12)))
            if size == 26:
                reference = updates
            else:
                self.assertEqual(updates, reference)

    def tiny(self):
        args = self.cfg["model_args"]
        args.update(latent_size=4, dim=8, depth=2, num_heads=2, window_size=2, shift_size=1,
                    memory_layers=[1], memory_dim=4, sample_steps=2)
        return PlanMeT(args, self.cfg["data_args"])

    def test_rollout_has_no_truth_feedback(self):
        model = self.tiny().eval()
        past = torch.randn(2, 6, 4, 4, 4)
        truth = torch.randn(2, 12, 4, 4, 4)
        torch.manual_seed(19)
        loss = model.rollout_vpred(past, truth)
        self.assertEqual(loss.shape, (12,))
        self.assertTrue(loss.isfinite().all())
        torch.manual_seed(19)
        torch.testing.assert_close(loss[0], model._flow_loss((past, truth[:, :1]), model.ema))
        truth[:, :6] = float("nan")
        torch.manual_seed(19)
        changed = model.rollout_vpred(past, truth)
        self.assertTrue(changed[:6].isnan().all())
        torch.testing.assert_close(loss[6:], changed[6:])

    def test_checkpoint_uses_rollout_mean(self):
        model = self.tiny()
        t = self.cfg["train_args"]
        model.n_train, model.n_val, model.n_val_rollout = 6, 5, 3
        def loader(n, frames):
            return DataLoader(TensorDataset(torch.randn(n, 6, 4, 4, 4), torch.randn(n, frames, 4, 4, 4)),
                              batch_size=2)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "checkpoints").mkdir()
            sig = signature_for(self.cfg, sum(p.numel() for p in model.velocity.parameters()), 6, 5)
            early = EarlyStopping(monitor=t["monitor_metric"], mode="min", patience=t["patience"],
                                  check_on_train_epoch_end=True)
            save = Storage(root, t, sig, early)
            trainer = pl.Trainer(accelerator="cpu", devices=1, callbacks=[early, save], logger=False,
                                 enable_model_summary=False, enable_progress_bar=False, num_sanity_val_steps=0,
                                 max_epochs=2, accumulate_grad_batches=3)
            trainer.fit(model, loader(6, 12), [loader(5, 1), loader(3, 12)])
            rows = [json.loads(s) for s in (root / "events.jsonl").read_text().splitlines()]
            epochs = [r for r in rows if r["event"] == "epoch"]
            for r in epochs:
                self.assertEqual(len(r["val_vpred_by_step"]), 12)
                self.assertAlmostEqual(sum(r["val_vpred_by_step"])/12, r["val_rollout_mse"], places=5)
                self.assertIn("val_loss", r)
            best = torch.load(root / "checkpoints/best.ckpt", map_location="cpu", weights_only=True)
            self.assertEqual(best["h20"]["epoch"], min(epochs, key=lambda r:r["val_rollout_mse"])["epoch"])
            self.assertEqual(latest(root, sig)[1]["epoch"], 2)
