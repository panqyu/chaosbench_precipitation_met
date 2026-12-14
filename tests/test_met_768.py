"""Fast CPU checks for the multi-GPU batch and checkpoint policy."""
import tempfile
import unittest
from pathlib import Path

import torch

from scripts.h20.train768 import (
    BATCH, EFFECTIVE, N_TRAIN, N_TRAIN_12, N_VAL, WORLDS, WindowBatches,
    accumulation, latest, production_config, publish, targets,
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


if __name__ == "__main__":
    unittest.main()
