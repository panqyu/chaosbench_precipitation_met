"""Joint forecasts share flow time across leads and preserve single-frame RNG order."""

import unittest
from unittest.mock import patch

import torch

from met_lfm.model import MeTLFM
from train import build_loaders


class ExposureLoaderTest(unittest.TestCase):
    def test_training_pool_changes_without_changing_epoch_size_or_validation(self):
        train, val, test = (torch.arange(a, b) for a, b in [(0, 7), (7, 10), (10, 14)])
        train.out_frames = val.out_frames = 12
        cfg = {"data_args": {}, "train_args": {"devices": 1}}
        with (
            patch("train.build_train_dataset", return_value=train),
            patch("train.build_dataset", side_effect=[val, val, test]) as build,
        ):
            baseline, _ = build_loaders(cfg, batch_size=3)
            build.assert_called_once_with(cfg["data_args"], "val", latents=True)
            cfg["data_args"]["include_val_test_in_train"] = True
            exposed, validation = build_loaders(cfg, batch_size=3)
            build.assert_called_with(cfg["data_args"], "test", latents=True)
        self.assertIs(baseline.dataset, train)
        self.assertIs(validation.dataset, val)
        self.assertEqual(len(exposed), len(baseline))
        self.assertEqual([int(x) for x in exposed.dataset], list(range(14)))
        self.assertEqual(len(set(exposed.sampler)), len(train))
        self.assertEqual([len(batch) for batch in exposed], [3, 3, 1])


class LoopedSequenceTest(unittest.TestCase):
    def setUp(self):
        self.model = MeTLFM(
            dict(backbone="looped_dit", latent_size=4, patch_size=2, dim=16, num_heads=4,
                 loop_split=[1, 1, 1], num_loops=4, fm_sigma=0, use_ema=True),
            dict(in_frames=13, out_frames=12),
        )
        self.history = torch.randn(2, 13, 4, 4, 4)
        self.future = torch.randn(2, 12, 4, 4, 4)

    @torch.no_grad()
    def test_joint_patch_and_readout_order(self):
        net = self.model.velocity
        # Every spatial patch gets the same nonzero sentinel tile in [p,p,T,C] order.
        tile = torch.arange(2 * 2 * 12 * 4, dtype=torch.float32).reshape(2, 2, 12, 4)
        net.head[-1].bias.copy_(tile.flatten())
        with patch.object(net.target_embed, "forward", wraps=net.target_embed.forward) as embed:
            exits = net(self.history, self.future, torch.rand(2), return_exits=True)
        torch.testing.assert_close(embed.call_args.args[0], self.future.flatten(1, 2))
        self.assertEqual(len(exits), 4)
        expected = tile.permute(2, 3, 0, 1).repeat(2, 1, 1, 2, 2)
        for prediction in exits:
            torch.testing.assert_close(prediction, expected)

    def test_all_leads_supervised_with_one_time_per_example(self):
        # Only the last lead differs from zero. A first-frame loss would miss it.
        future = torch.zeros_like(self.future)
        future[:, -1] = 3
        time = torch.tensor([0.25, 0.75])
        net = self.model.velocity
        with (
            patch("torch.rand", return_value=time),
            patch("torch.randn_like", side_effect=torch.zeros_like),
            patch.object(net, "forward", wraps=net.forward) as predict,
            patch.object(self.model, "log"),
        ):
            loss = self.model.training_step((self.history, future), 0)
            val = self.model.validation_step((self.history, future), 0)
        torch.testing.assert_close(predict.call_args.args[1], future * time[:, None, None, None, None])
        self.assertAlmostEqual(loss.item(), 2 * 9 / 12)
        self.assertAlmostEqual(val.item(), 9 / 12)
        loss.backward()
        self.assertGreater(net.head[-1].weight.grad.abs().sum().item(), 0)

    def test_one_integration_per_block_and_paired_noise(self):
        net = self.model.ema
        ref = torch.Generator().manual_seed(91)
        expected = torch.stack([torch.randn(2, 4, 4, 4, generator=ref) for _ in range(24)], dim=1)
        for leads, blocks in [(5, 1), (12, 1), (14, 2), (24, 2)]:
            with (
                self.subTest(leads=leads),
                patch.object(net, "encode_history", wraps=net.encode_history) as encode,
                patch.object(net, "predict_velocity", side_effect=lambda x, t, prefix: torch.ones_like(x)) as predict,
            ):
                frames = self.model.forecast_latents(
                    self.history, leads, steps=2, generator=torch.Generator().manual_seed(91)
                )
                torch.testing.assert_close(frames, expected[:, :leads] + 1)
                self.assertEqual(encode.call_count, blocks)
                self.assertEqual(predict.call_count, 2 * blocks)
                if blocks > 1:
                    context = torch.cat((self.history[:, -1:], frames[:, :12]), dim=1)
                    torch.testing.assert_close(encode.call_args_list[1].args[0], context)

    def test_reject_wrong_target_length_and_met_multiframe(self):
        with self.assertRaisesRegex(ValueError, "12"):
            self.model._flow_loss((self.history, self.future[:, :1]), self.model.velocity)
        with self.assertRaisesRegex(ValueError, "out_frames"):
            MeTLFM({"backbone": "met"}, {"out_frames": 12})


if __name__ == "__main__":
    unittest.main()
