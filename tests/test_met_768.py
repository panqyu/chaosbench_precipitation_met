"""Fast CPU checks for the multi-GPU batch and checkpoint policy."""
import tempfile
import unittest
from pathlib import Path

import torch

from scripts.h20.train768 import (
    BATCH, EFFECTIVE, N_TRAIN, N_TRAIN_12, N_VAL, WORLDS, WindowBatches,
    accumulation, latest, production_config, publish, signature_for, targets,
)


class TrainingPlanTests(unittest.TestCase):
    def test_complete_updates_across_world_sizes(self):
        for count in (N_TRAIN, N_TRAIN_12, N_VAL):
            for world in WORLDS:
                with self.subTest(count=count, world=world):
                    steps = accumulation(world)
                    ranks = [WindowBatches(range(count), i, world, 42, False) for i in range(world)]
                    streams = list(zip(*ranks))
                    self.assertEqual(len(streams), len(ranks[0]))
                    windows = []
                    for start in range(0, len(streams), steps):
                        batches = [batch for row in streams[start:start + steps] for batch in row]
                        self.assertTrue(all(0 < len(batch) <= BATCH for batch in batches))
                        actual = min(EFFECTIVE, count - len(windows))
                        self.assertEqual(sum(map(len, batches)), actual)
                        windows.extend(i for batch in batches for i in batch)
                    self.assertEqual(windows, list(range(count)))

    def test_shuffle_survives_resize(self):
        def order(world, epoch):
            ranks = [WindowBatches(range(447), i, world, 42, True) for i in range(world)]
            for rank in ranks:
                rank.sampler.set_epoch(epoch)
            return [i for row in zip(*ranks) for batch in row for i in batch]
        reference = order(2, 3)
        self.assertNotEqual(reference, order(2, 4))
        for world in WORLDS:
            self.assertEqual(reference, order(world, 3))

    def test_invalid_partition(self):
        with self.assertRaises(ValueError):
            accumulation(3)
        with self.assertRaises(ValueError):
            WindowBatches(range(EFFECTIVE + 1), 0, 2, 42, False)

    def test_checkpoint_policy(self):
        cfg = production_config(Path(__file__).resolve().parents[1] / "configs/met_sevir_768.yaml")
        plan = cfg["train_args"]
        self.assertEqual(targets(1, False, False, plan), [])
        self.assertEqual(targets(2, False, False, plan), ["last.ckpt"])
        self.assertEqual(targets(3, True, False, plan), ["best.ckpt"])
        self.assertEqual(targets(5, False, True, plan), ["last.ckpt"])
        for epoch in (100, 200, 300):
            self.assertEqual(targets(epoch, True, False, plan),
                             ["best.ckpt", "last.ckpt", f"epoch_{epoch}.ckpt"])

    def test_nonfinite_save_preserves_last(self):
        sig = dict(params=1, train=408, patience=32, milestones=[100])
        state = {
            "h20": dict(signature=sig, epoch=2, wait_count=0, best_val=0.5),
            "epoch": 1, "global_step": 2, "loops": {"fit_loop": {}},
            "callbacks": {"EarlyStopping": dict(wait_count=0, best_score=0.5, patience=32)},
            "state_dict": {"velocity.w": torch.ones(1), "ema.w": torch.ones(1)},
            "optimizer_states": [{"state": {0: dict(step=2, exp_avg=torch.zeros(1),
                                                     exp_avg_sq=torch.zeros(1))}}],
        }
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            root = out / "checkpoints"
            root.mkdir()
            pending = root / ".pending.ckpt"
            torch.save(state, pending)
            publish(pending, ["best.ckpt", "last.ckpt"], sig, 2)
            self.assertEqual(latest(out, sig)[1]["epoch"], 2)
            before = (root / "last.ckpt").read_bytes()
            state["state_dict"]["ema.w"][0] = float("nan")
            torch.save(state, pending)
            with self.assertRaises(ValueError):
                publish(pending, ["last.ckpt"], sig, 2)
            self.assertEqual((root / "last.ckpt").read_bytes(), before)

    def test_rollout_transfer_then_local_resume(self):
        configs = Path(__file__).resolve().parents[1] / "configs"
        old = production_config(configs / "met_sevir_768_stochastic_rollout.yaml")
        new = production_config(configs / "met_sevir_768_rollout_resume100_h100_2gpu.yaml")
        self.assertEqual(new["train_args"]["milestones"], list(range(55, 101, 5)))
        self.assertEqual(accumulation(new["train_args"]["devices"]), 8)
        self.check_rollout_transfer(old, new)

    def test_swin_in6_rollout_transfer_then_local_resume(self):
        configs = Path(__file__).resolve().parents[1] / "configs"
        old = production_config(configs / "met_sevir_768_swin_in6_rollout_h100_2gpu.yaml")
        new = production_config(configs / "met_sevir_768_swin_in6_rollout_resume100_h100_2gpu.yaml")
        t = new["train_args"]
        src = Path(old["train_args"]["output_dir"]) / "checkpoints/epoch_050.ckpt"
        self.assertEqual(Path(t["resume_from_checkpoint"]), src)
        self.assertNotIn("warm_start_checkpoint", t)
        self.assertNotEqual(t["output_dir"], old["train_args"]["output_dir"])
        self.assertEqual((t["max_epochs"], t["monitor_metric"]), (100, "val_rollout_mse"))
        self.assertEqual(accumulation(t["devices"], t["batch_size"]), 6)
        self.check_rollout_transfer(old, new)

    def check_rollout_transfer(self, old, new):
        model = old["model_args"]
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            src = out / "epoch_050.ckpt"
            new["train_args"]["resume_from_checkpoint"] = str(src)
            sig = signature_for(new, 1, N_TRAIN_12, N_VAL)
            original = signature_for(old, 1, N_TRAIN_12, N_VAL)
            with self.assertRaises(FileNotFoundError):
                latest(out, sig)
            state = {
                "h20": dict(signature=original, epoch=50, step=5700, reason="max_epochs",
                            wait_count=47, best_val=0.26),
                "epoch": 49, "global_step": 5700, "loops": {"fit_loop": {}},
                "callbacks": {"EarlyStopping": dict(wait_count=47, best_score=0.26, patience=50)},
                "state_dict": {"velocity.w": torch.ones(1), "ema.w": torch.ones(1)},
                "optimizer_states": [{"param_groups": [dict(lr=model["learning_rate"],
                                                            weight_decay=model["weight_decay"])],
                                      "state": {0: dict(step=5700, exp_avg=torch.zeros(1),
                                                        exp_avg_sq=torch.zeros(1))}}],
            }
            state["h20"]["reason"] = "pause"
            torch.save(state, src)
            with self.assertRaisesRegex(RuntimeError, "completed"):
                latest(out, sig)
            state["h20"]["reason"] = "max_epochs"
            state["optimizer_states"][0]["param_groups"][0]["lr"] = 0.0
            torch.save(state, src)
            with self.assertRaisesRegex(RuntimeError, "AdamW"):
                latest(out, sig)
            state["optimizer_states"][0]["param_groups"][0]["lr"] = model["learning_rate"]
            torch.save(state, src)
            path, meta = latest(out, sig, scan_source=True)
            self.assertEqual((path, meta["epoch"], meta["wait_count"]), (src, 50, 47))
            self.assertNotEqual(meta["reason"], "max_epochs")
            with self.assertRaisesRegex(RuntimeError, "signature"):
                latest(out, dict(sig, data=dict(sig["data"], stride={"storm": 12})))
            state["h20"].update(signature=sig, epoch=52, step=5928, reason=None)
            state.update(epoch=51, global_step=5928)
            state["callbacks"]["EarlyStopping"]["patience"] = 100
            state["optimizer_states"][0]["state"][0]["step"] = 5928
            (out / "checkpoints").mkdir()
            torch.save(state, out / "checkpoints/last.ckpt")
            self.assertEqual(latest(out, sig)[1]["epoch"], 52)


if __name__ == "__main__":
    unittest.main()
