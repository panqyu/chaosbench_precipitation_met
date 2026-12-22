import json
import sys
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import torch
import yaml
from torch.utils.data import TensorDataset

import eval as evaluator
from met_lfm.comparison import check_pair
from met_lfm.config import load_config
from met_lfm.model import MeTLFM


class ValidationEvalTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.data = dict(in_frames=3, out_frames=1, latent_stats_path="stats.json")
        self.options = dict(split="test", rollout=2, members=2, steps=1, seed=13, batch_size=2)
        self.met = self.model_files("met")
        self.loop = self.model_files("looped_dit")
        self.common = ["eval.py", "--config", self.met[0], "--checkpoint", self.met[1], "--device", "cpu"]
        self.paired = self.common + ["--compare-config", self.loop[0], "--compare-checkpoint", self.loop[1]]

    def model_files(self, backbone):
        model = dict(backbone=backbone, dim=16, num_heads=4, depth=1, memory_layers=[1],
                     memory_dim=8, latent_size=4, patch_size=2, loop_split=[1, 1, 1],
                     num_loops=2, use_ema=True, vae_checkpoint_path="ae.pt")
        config = dict(model_args=model, data_args=self.data, eval_args=self.options)
        path = self.root / f"{backbone}.yaml"
        path.write_text(yaml.safe_dump(config), encoding="utf-8")
        ckpt = self.root / f"{backbone}.ckpt"
        torch.save({"state_dict": MeTLFM(model, self.data).state_dict(),
                    "hyper_parameters": {"model_args": model}}, ckpt)
        return str(path), str(ckpt)

    def run_cli(self, args):
        # Real model rollouts and streaming metrics, tiny synthetic pixel dataset and AE.
        dataset = TensorDataset(torch.zeros(4, 3, 1, 16, 16), torch.zeros(4, 2, 1, 16, 16))
        dataset.windows = [("storm", "A", 0, 0), ("storm", "A", 0, 4),
                           ("random", "A", 0, 0), ("storm", "B", 1, 0)]
        noises = []
        randn = torch.randn

        def sample(*shape, **kwargs):
            noise = randn(*shape, **kwargs)
            if "generator" in kwargs:
                noises.append(noise.clone())
            return noise

        def encode(ae, x, *args, **kwargs):
            return x[:, :, :, ::4, ::4].expand(-1, -1, 4, -1, -1)

        def decode(ae, z, *args, **kwargs):
            # Keep strong-event scores undefined; MSE still distinguishes models.
            return (z[:, :, :1].sigmoid() * 0.5).repeat_interleave(4, -1).repeat_interleave(4, -2)

        with ExitStack() as stack:
            stack.enter_context(patch.object(sys, "argv", args + ["--output-dir", str(self.root)]))
            build = stack.enter_context(patch.object(evaluator, "build_dataset", return_value=dataset))
            stack.enter_context(patch.object(evaluator, "load_autoencoder"))
            stack.enter_context(patch.object(evaluator, "load_latent_stats", return_value=(0, 1)))
            encoder = stack.enter_context(patch.object(evaluator, "encode_frames", side_effect=encode))
            stack.enter_context(patch.object(evaluator, "decode_frames", side_effect=decode))
            stack.enter_context(patch("torch.randn", side_effect=sample))
            evaluator.main()
        return build, encoder, noises

    def read(self, name):
        return json.loads((self.root / name).read_text(encoding="utf-8"))

    def test_parallel_members_match_single_process(self):
        args = self.common + ["--members", "4", "--limit-samples", "3"]
        self.run_cli(args)
        expected = self.read("metrics.json")
        # Replay rank 1 before rank 0, including the one-window final batch.
        remote = []
        def gather(parts, local):
            parts[0].copy_(local)
            if rank == 1:
                remote.append(local.clone())
            parts[1].copy_(local if rank == 1 else remote.pop(0))
        with (patch.dict("os.environ", WORLD_SIZE="2"),
              patch.object(evaluator.dist, "init_process_group"),
              patch.object(evaluator.dist, "destroy_process_group"),
              patch.object(evaluator.dist, "all_gather", side_effect=gather)):
            for rank in (1, 0):
                with patch.object(evaluator.dist, "get_rank", return_value=rank):
                    self.run_cli(args + ["--parallel-members"])
        self.assertFalse(remote)
        actual = self.read("metrics.json")
        for scores in (expected, actual):
            scores.pop("avg_time_per_ensemble_prediction_sec")
        self.assertEqual(actual, expected)

    def test_paired_validation_uses_matching_noise_and_partial_last_batch(self):
        build, encoder, noises = self.run_cli(self.paired + ["--limit-samples", "3", "--seed", "0", "--loops", "1"])
        build.assert_called_once()
        self.assertEqual(build.call_args.args[1], "val")
        self.assertEqual(build.call_args.kwargs, {"latents": False, "forecast_frames": 2})
        self.assertEqual(encoder.call_count, 2)
        self.assertEqual(len(noises), 16)  # two batches, two models, two members, two leads
        for batch in (0, 8):
            for i in range(4):
                torch.testing.assert_close(noises[batch + i], noises[batch + 4 + i])
        self.assertFalse(torch.equal(noises[0], noises[2]))
        report = self.read("comparison.json")
        met, loop = self.read("met/metrics.json"), self.read("looped_dit/metrics.json")
        self.assertEqual((report["split"], report["num_samples"], report["seed"]), ("val", 3, 0))
        self.assertEqual(report["num_loops"], 1)
        self.assertTrue(report["use_ema"])
        self.assertEqual(report["lead_minutes"], [5, 10])
        self.assertIsNone(report["csi_by_threshold"]["219"]["delta"])
        self.assertEqual(report["by_lead_minutes"]["10"]["CRPS"]["delta"],
                         loop["crps_t_list"][1] - met["crps_t_list"][1])
        self.assertEqual(report["num_available"], 4)
        self.assertIn("部分窗口", (self.root / "comparison.md").read_text(encoding="utf-8"))

    def test_c2ot_pair_uses_same_noise_and_checks_training_weight(self):
        cfg = load_config(self.met[0])
        cfg["model_args"]["c2ot_weight"] = 576.
        path, weights = self.root / "c2ot.yaml", self.root / "c2ot.ckpt"
        path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
        args = self.common + ["--compare-config", str(path), "--compare-checkpoint"]
        with self.assertRaisesRegex(ValueError, "c2ot_weight"):
            self.run_cli(args + [self.met[1]])
        ckpt = torch.load(self.met[1], weights_only=True)
        ckpt["hyper_parameters"]["model_args"] = cfg["model_args"]
        torch.save(ckpt, weights)
        _, encoder, draws = self.run_cli(args + [str(weights), "--limit-samples", "2"])
        encoder.assert_called_once()
        for i in range(4):
            torch.testing.assert_close(draws[i], draws[4+i])
        report = self.read("comparison.json")
        self.assertEqual(report["delta"], "c2ot - baseline")
        self.assertEqual(report["c2ot_weight"], 576.)
        self.assertEqual(report["summary"]["MSE ↓"]["delta"], 0)
        self.assertNotIn("Looped", (self.root / "comparison.md").read_text(encoding="utf8"))

    def test_paired_block_forecasts_use_matching_lead_noise(self):
        for block in (2, 3):
            self.data["out_frames"] = block
            self.model_files("looped_dit")
            _, _, draws = self.run_cli(self.paired + ["--members", "1"])
            for base in (0, 2 + block):
                for lead in range(2):
                    torch.testing.assert_close(draws[base + lead], draws[base + 2 + lead])
            loop = self.read("looped_dit/metrics.json")
            self.assertEqual((loop["out_frames"], loop["velocity_evals_per_member"]), (block, 1))
            self.assertEqual(self.read("met/metrics.json")["velocity_evals_per_member"], 2)
            self.assertEqual(self.read("comparison.json")["looped_out_frames"], block)

    def test_exposure_pair_uses_independent_best_checkpoints(self):
        cfg = load_config(self.loop[0])
        ckpt = torch.load(self.loop[1], weights_only=False)
        ckpt.update(epoch=88, global_step=21538)
        torch.save(ckpt, self.loop[1])
        cfg["data_args"]["include_val_test_in_train"] = True
        path, weights = self.root / "exposed.yaml", self.root / "exposed.ckpt"
        path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
        args = ["eval.py", "--config", self.loop[0], "--checkpoint", self.loop[1],
                "--compare-config", str(path), "--compare-checkpoint", str(weights), "--split", "test"]
        with self.assertRaisesRegex(ValueError, "include_val_test_in_train"):
            self.run_cli(args[:-3] + [self.loop[1]])
        ckpt["hyper_parameters"]["data_args"] = cfg["data_args"]
        torch.save(dict(ckpt, epoch=94, global_step=22990), weights)
        build, _, _ = self.run_cli(args)
        self.assertEqual(build.call_args.args[1], "test")
        self.assertTrue(self.read("exposed/metrics.json")["include_val_test_in_train"])
        self.assertEqual(self.read("baseline/metrics.json")["mse_from_mean_mean"],
                         self.read("exposed/metrics.json")["mse_from_mean_mean"])
        report = self.read("comparison.json")
        self.assertEqual(report["delta"], "exposed - baseline")
        self.assertEqual(report["summary"]["MSE ↓"]["delta"], 0)
        self.assertNotIn("global_step", report)
        text = (self.root / "comparison.md").read_text(encoding="utf-8")
        self.assertIn("数据泄漏", text)
        for group, epoch, step in (("baseline", 88, 21538), ("exposed", 94, 22990)):
            scores = self.read(f"{group}/metrics.json")
            self.assertEqual((scores["epoch"], scores["global_step"]), (epoch, step))
            self.assertEqual((report[f"{group}_epoch"], report[f"{group}_global_step"]), (epoch, step))
            self.assertIn(f"epoch {epoch}（{step} 步）", text)

        last = self.root / "last.ckpt"
        torch.save(ckpt, last)
        with self.assertRaisesRegex(ValueError, "mix"):
            self.run_cli(args[:-3] + [str(last)])

    def test_single_split_selection(self):
        for flags, split in [([], "test"), (["--split", "val"], "val")]:
            self.run_cli(self.common + flags + ["--limit-samples", "1", "--members", "1"])
            result = self.read("metrics.json")
            self.assertEqual((result["split"], result["num_samples"]), (split, 1))
            self.assertFalse((self.root / "comparison.json").exists())

    def test_event_limit_before_sample_limit(self):
        path = Path(self.met[0])
        cfg = load_config(path)
        for limit, flags, expected in [(2, [], 3), (1, ["--limit-samples", "4"], 2),
                                       (2, ["--limit-samples", "1"], 1), (5, [], 4), (None, [], 4)]:
            with self.subTest(limit=limit, flags=flags):
                cfg["eval_args"]["limit_events"] = limit
                path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
                self.run_cli(self.common + flags)
                result = self.read("metrics.json")
                self.assertEqual(result["limit_events"], limit)
                self.assertEqual((result["num_samples"], result["num_available"]), (expected, 4))

    def test_reject_incompatible_attention_settings(self):
        for name, value in [("num_heads", 2), ("use_xsa", False)]:
            cfg = load_config(self.loop[0])
            cfg["model_args"][name] = value
            with self.assertRaisesRegex(ValueError, name):
                evaluator.ForecastRun(cfg, Path(self.loop[1]), torch.device("cpu"), 2, 1, 42)

    def test_reject_misaligned_configs(self):
        met, loop = load_config(self.met[0]), load_config(self.loop[0])
        with self.assertRaisesRegex(ValueError, "MeT"):
            check_pair(loop, met)
        loop["data_args"]["vil_norm"] = "linear"
        check_pair(met, loop)
        loop["data_args"]["stride"] = {"storm": 3}
        with self.assertRaisesRegex(ValueError, "stride"):
            check_pair(met, loop)


if __name__ == "__main__":
    unittest.main()
