import unittest
from unittest.mock import patch

import torch

from met_lfm.looped_dit import exclusive_self_attention
from met_lfm.model import MeTLFM


def make_model(loops=3, **options):
    return MeTLFM(
        dict(
            backbone="looped_dit", latent_size=4, patch_size=2, dim=16, num_heads=4,
            loop_split=[1, 1, 1], num_loops=loops, use_ema=False, **options,
        ),
        {"in_frames": 3, "out_frames": 1},
    )


class LoopedDiTTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(12)
        self.history = torch.randn(2, 3, 4, 4, 4)
        self.noisy = torch.randn(2, 4, 4, 4)
        self.time = torch.tensor([0.1, 0.9])

    def test_shared_core_and_readouts(self):
        net = make_model().velocity
        # Upstream initializes the last projection to zero.
        torch.nn.init.normal_(net.head[-1].weight, std=0.1)
        inputs = self.history, self.noisy, self.time
        with (
            patch.object(net.core[0], "forward", wraps=net.core[0].forward) as core,
            patch.object(net, "_decode", wraps=net._decode) as decode,
        ):
            outputs = net(*inputs, return_exits=True)
            self.assertEqual((core.call_count, decode.call_count), (3, 3))
            self.assertEqual(len(outputs), 3)
            for output in outputs:
                self.assertEqual(output.shape, self.noisy.shape)
            torch.testing.assert_close(net(*inputs), outputs[-1])
            self.assertEqual((core.call_count, decode.call_count), (6, 4))

        shorter = make_model(loops=1).velocity
        shorter.load_state_dict(net.state_dict(), strict=True)
        torch.testing.assert_close(shorter(*inputs), outputs[0])
        self.assertFalse(torch.allclose(outputs[0], outputs[-1]))

    def test_history_time_and_gradients(self):
        model = make_model()
        net = model.velocity
        torch.nn.init.normal_(net.head[-1].weight, std=0.1)
        prefix = net.encode_history(self.history)
        before = prefix.detach().clone()
        output = net.predict_velocity(self.noisy, self.time, prefix)
        torch.testing.assert_close(prefix, before)
        torch.testing.assert_close(output, model(self.history, self.noisy, self.time))
        reordered = model(self.history.flip(1), self.noisy, self.time)
        self.assertFalse(torch.allclose(output, reordered))
        self.assertFalse(torch.allclose(output, net.predict_velocity(self.noisy, self.time.flip(0), prefix)))
        loss = model._flow_loss((self.history, self.noisy[:, None]), net, supervise_exits=True)
        loss.backward()
        for name, param in net.named_parameters():
            self.assertIsNotNone(param.grad, name)
            self.assertTrue(torch.isfinite(param.grad).all(), name)
        self.assertGreater(net.core[0].target.qkv[1].weight.grad.abs().sum().item(), 0)

    def test_final_plus_mean_and_single_loop_loss(self):
        batch = self.history, torch.zeros_like(self.noisy[:, None])
        model = make_model(fm_sigma=0)
        outputs = [torch.full_like(self.noisy, value) for value in (1, 2, 3)]
        with (
            patch("torch.randn_like", return_value=torch.zeros_like(self.noisy)),
            patch.object(model.velocity, "forward", side_effect=[outputs, outputs[-1]]),
            patch.object(model, "log"),
        ):
            self.assertEqual(model.training_step(batch, 0).item(), 9 + (1 + 4) / 2)
            self.assertEqual(model.validation_step(batch, 0).item(), 9)
        single = make_model(loops=1)
        self.assertFalse(single.deep_supervision)
        self.assertFalse(make_model(deep_supervision=False).deep_supervision)

    def test_xsa_only_in_core(self):
        net = make_model().velocity
        self.assertTrue(net.core[0].xsa)
        self.assertFalse(net.pre[0].xsa or net.post[0].xsa or net.preamble[0].xsa)
        self.assertFalse(make_model(use_xsa=False).velocity.core[0].xsa)
        values = torch.randn(2, 4, 8, 4)
        out = exclusive_self_attention(torch.randn_like(values), values)
        self.assertLess((out * values).sum(-1).abs().max().item(), 2e-6)

    @torch.no_grad()
    def test_rollout_reuses_history_only_within_each_frame(self):
        model = make_model()
        with patch.object(model.velocity, "encode_history", wraps=model.velocity.encode_history) as encode:
            out = model.forecast_latents(self.history, 2, steps=3, generator=torch.Generator().manual_seed(7))
        self.assertEqual(encode.call_count, 2)
        expected = torch.cat((self.history[:, 1:], out[:, :1]), dim=1)
        torch.testing.assert_close(encode.call_args_list[1].args[0], expected)
        self.assertEqual(out.shape, (2, 2, 4, 4, 4))
        self.assertTrue(out.isfinite().all())


if __name__ == "__main__":
    unittest.main()
