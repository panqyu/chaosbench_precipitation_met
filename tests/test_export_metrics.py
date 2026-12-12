"""A public snapshot contains only complete, numeric, active-lineage rows."""
import csv
import json
import tempfile
import unittest
from pathlib import Path

from scripts.h20.export_metrics import COLUMNS, completed, numeric_csv


def start(epoch):
    return dict(event="start", params=133974288, next_epoch=epoch,
                global_step=127 * (epoch - 1), devices="private")


def epoch(n, val, wait=0):
    return dict(event="epoch", epoch=n, global_step=127 * n, train_loss=0.4,
                val_loss=val, world=4, train_s=80, val_s=10, wall_s=100,
                wait_count=wait, unrelated_field="private")


class SnapshotTests(unittest.TestCase):
    def read_events(self, events):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            lines = "".join(json.dumps(e) + "\n" for e in events) + '{"event":"unfinished'
            (run / "events.jsonl").write_text(lines, encoding="utf-8")
            return completed(run)

    def test_resume_replaces_abandoned_epoch(self):
        rows = self.read_events([start(1), epoch(1, 0.5), epoch(2, 0.4), start(2),
                                 dict(event="progress"), epoch(2, 0.6, 1)])
        text = numeric_csv(rows)
        self.assertNotIn("private", text)
        table = list(csv.DictReader(text.splitlines()))
        self.assertEqual(tuple(table[0]), COLUMNS)
        self.assertEqual([float(r["val_loss_epoch"]) for r in table], [0.5, 0.6])

    def test_rejects_gaps_bad_counts_and_invalid_numbers(self):
        for bad in (epoch(3, 0.2), epoch(2, 0.5), epoch(2, float("nan")), epoch(2, "invalid")):
            with self.subTest(epoch=bad):
                with self.assertRaises(ValueError):
                    numeric_csv(self.read_events([start(1), epoch(1, 0.5), bad]))


if __name__ == "__main__":
    unittest.main()
