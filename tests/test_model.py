import unittest
from unittest.mock import patch

import torch

from met_lfm.model import MeTLFM, fourier_ap_loss


def make_model(**options):
    return MeTLFM(
        {
            "latent_size": 4,
            "patch_size": 2,
            "dim": 16,
            "depth": 3,
            "num_heads": 4,
            "memory_layers": [1, 2],
            "memory_dim": 7,
            "sample_steps": 2,
            "use_ema": False,
            **options,
        },
        {"in_frames": 3, "out_frames": 1},
    ).eval()


class MeTLFMTest(unittest.TestCase):
    def test_two_step_training_uses_a_free_forecast(self):
        model = make_model(fourier_ap_weight=0.05, rollout_weight=0.25).train()
        history = torch.randn(2, 3, 4, 4, 4)
        future = torch.randn(2, 2, 4, 4, 4)
        with (
            patch.object(model, "log"),
            patch.object(model, "log_dict") as log,
            patch.object(model, "_flow_step", wraps=model._flow_step) as steps,
            patch.object(model, "forecast_latents", wraps=model.forecast_latents) as forecast,
        ):
            torch.manual_seed(123)
            loss = model.training_step((history, future), 0)
            forecast.assert_called_once_with(history, n_frames=1, use_ema=False)
            self.assertEqual(steps.call_count, 2)
            shifted, target = steps.call_args.args[:2]
            torch.testing.assert_close(shifted[:, :-1], history[:, 1:])
            torch.testing.assert_close(target, future[:, 1])
            self.assertFalse(shifted.requires_grad)
            terms = log.call_args.args[0]
            expected = (terms["train_fm_loss"] + 0.05 * terms["train_ap_loss"]
                        + 0.25 * terms["train_rollout_loss"])
            torch.testing.assert_close(loss, expected)
            loss.backward()
            for param in model.velocity.parameters():
                self.assertIsNotNone(param.grad)
                self.assertTrue(param.grad.isfinite().all())

            # A changed first label may affect the first loss, never the second input.
            changed = future.clone()
            changed[:, 0] += 5
            torch.manual_seed(123)
            model.training_step((history, changed), 1)
            torch.testing.assert_close(steps.call_args.args[0], shifted)
            torch.testing.assert_close(log.call_args.args[0]["train_rollout_loss"],
                                       terms["train_rollout_loss"])

    def test_auxiliaries_are_train_only_and_independent(self):
        history = torch.randn(1, 3, 4, 4, 4)
        future = torch.randn(1, 2, 4, 4, 4)
        model = make_model(fourier_ap_weight=0.05)
        with patch.object(model, "log"), patch.object(model, "log_dict") as log:
            torch.manual_seed(7)
            with patch.object(model, "forecast_latents") as forecast:
                loss = model.training_step((history, future[:, :1]), 0)
                forecast.assert_not_called()
            terms = log.call_args.args[0]
            self.assertEqual(set(terms), {"train_fm_loss", "train_ap_loss"})
            torch.testing.assert_close(loss, terms["train_fm_loss"] + 0.05 * terms["train_ap_loss"])
            model.rollout_weight = 0.25
            torch.manual_seed(7)
            val = model.validation_step((history, future[:, :1]), 0)
            torch.testing.assert_close(val, terms["train_fm_loss"])
            log.assert_called_once()
            with self.assertRaisesRegex(ValueError, "target latents"):
                model.training_step((history, future[:, :1]), 0)
            model.fourier_ap_weight = 0
            model.training_step((history, future), 0)
            self.assertEqual(set(log.call_args.args[0]), {"train_fm_loss", "train_rollout_loss"})

    def test_fourier_ap_finite_at_zero_and_wraps_phase(self):
        x = torch.zeros(1, 4, 4, 4, requires_grad=True)
        loss = fourier_ap_loss(x, torch.ones_like(x))
        loss.backward()
        self.assertTrue(x.grad.isfinite().all())
        torch.testing.assert_close(fourier_ap_loss(-torch.ones_like(x), 2 * torch.ones_like(x)),
                                   torch.tensor(0.25 * (1 + torch.pi / 16)))

    @torch.no_grad()
    def test_linear_patchification_order(self):
        net = make_model().velocity
        net.patch_embed.weight.copy_(torch.eye(16))
        net.patch_embed.bias.zero_()
        net.spatial_embed.zero_()
        net.frame_embed.zero_()
        frame = torch.arange(64, dtype=torch.float32).reshape(1, 1, 4, 4, 4)
        expected = torch.stack([
            frame[0, 0, :, row:row + 2, column:column + 2].flatten()
            for row in (0, 2)
            for column in (0, 2)
        ])
        torch.testing.assert_close(net._embed_frames(frame, start=0)[0, 0], expected)

    @torch.no_grad()
    def test_cached_prefix_matches_concatenated_causal_pass(self):
        net = make_model().velocity
        for memory in net.memory.values():
            memory.readout.weight.normal_(std=0.1)
        history = torch.randn(2, 3, 4, 4, 4)
        noisy = torch.randn(2, 4, 4, 4)
        time = torch.tensor([0.3, 0.8])

        past_tokens = net._embed_frames(history, start=0)
        expected_past, prefix = net._run_blocks(past_tokens)
        prefix_velocity = net.predict_velocity(noisy, time, prefix)

        suffix_tokens = net._embed_frames(noisy[:, None], start=3)
        angles = 1000.0 * time[:, None] * net.flow_frequencies
        flow_embed = net.flow_embed(torch.cat((angles.cos(), angles.sin()), dim=-1))
        sequence = torch.cat((past_tokens, suffix_tokens + flow_embed[:, None, None]), dim=1)
        for layer, spatial in enumerate(net.blocks, start=1):
            sequence = spatial(sequence.flatten(0, 1)).reshape_as(sequence)
            if str(layer) in net.memory:
                sequence, _ = net.memory[str(layer)](sequence, None)
            if layer == net.memory_layers[-1]:
                torch.testing.assert_close(sequence[:, :-1], expected_past)
        patches = net.velocity_head(sequence[:, -1]).reshape(2, 2, 2, 4, 2, 2)
        full_velocity = patches.permute(0, 3, 1, 4, 2, 5).reshape(2, 4, 4, 4)
        torch.testing.assert_close(prefix_velocity, full_velocity)

    def test_rollout_reuses_prefix_then_slides_normalized_window(self):
        model = make_model()
        history = torch.arange(192, dtype=torch.float32).reshape(1, 3, 4, 4, 4)
        expected_generator = torch.Generator().manual_seed(7)
        expected = torch.stack([
            torch.randn((1, 4, 4, 4), generator=expected_generator) + 1
            for _ in range(2)
        ], dim=1)

        with (
            patch.object(model.velocity, "encode_history", wraps=model.velocity.encode_history) as encode,
            patch.object(model.velocity, "predict_velocity", side_effect=lambda x, time, state: torch.ones_like(x))
            as predict,
        ):
            forecast = model.forecast_latents(
                history, n_frames=2, generator=torch.Generator().manual_seed(7)
            )

        torch.testing.assert_close(forecast, expected)
        self.assertEqual(encode.call_count, 2)
        self.assertEqual(predict.call_count, 4)
        torch.testing.assert_close(encode.call_args_list[0].args[0], history)
        torch.testing.assert_close(
            encode.call_args_list[1].args[0], torch.cat((history[:, 1:], expected[:, :1]), dim=1)
        )
        prefixes = [call.args[2] for call in predict.call_args_list]
        self.assertIs(prefixes[0], prefixes[1])
        self.assertIs(prefixes[2], prefixes[3])
        self.assertIsNot(prefixes[0], prefixes[2])
        times = [call.args[1].item() for call in predict.call_args_list]
        self.assertEqual(times, [0.0, 0.5, 0.0, 0.5])


if __name__ == "__main__":
    unittest.main()
