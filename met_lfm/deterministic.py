"""Dual-scale deterministic Swin-MeT on standardized SEVIR VIL latents."""

import copy
import math

import lightning.pytorch as pl
import torch
from torch import nn
from torch.nn import functional as F

from met_lfm.model import SpatialBlock, TokenMemory


class FP32TokenMemory(TokenMemory):
    def _recur(self, sequences, state):
        # cuDNN can pick FP16 under BF16 autocast and underflow small TF gradients.
        with torch.autocast(device_type=sequences.device.type, enabled=False):
            return self.gru(sequences.float(), state)


class DualScaleSwinMeT(nn.Module):
    """48²×128 → 24²×512 → 48²×128, with a recurrent fine-grid skip."""

    def __init__(self, grid=48, drop_path=0.2):
        super().__init__()
        self.stem = nn.Conv2d(4, 128, 3, padding=1)
        self.pos = nn.Parameter(torch.empty(1, grid**2, 128))
        nn.init.trunc_normal_(self.pos, std=0.02)
        self.blocks = nn.ModuleList()
        for i in range(1, 19):
            dim, size = (512, grid // 2) if 4 <= i <= 15 else (128, grid)
            self.blocks.append(SpatialBlock(dim, dim // 32, size, 8, 0 if i % 2 else 4, drop_path))
        self.memory = nn.ModuleDict({
            "3": FP32TokenMemory(128, 192),
            "6": FP32TokenMemory(512, 768),
            "9": FP32TokenMemory(512, 768),
            "12": FP32TokenMemory(512, 768),
        })
        self.down = nn.PixelUnshuffle(2)
        self.up = nn.PixelShuffle(2)
        self.fuse = nn.Linear(256, 128)
        self.head = nn.Sequential(nn.LayerNorm(128), nn.Linear(128, 4))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward_sequence(self, x, states, *, warm=False):
        """Predict one step from each input frame, carrying four GRU states."""
        b, t, _, h, w = x.shape
        z = self.stem(x.flatten(0, 1)).flatten(2).transpose(1, 2)
        z = z + self.pos.to(z.dtype)
        updated = {}
        for i, block in enumerate(self.blocks, 1):
            z = block(z, t)
            key = str(i)
            if key in self.memory:
                z, updated[key] = self.memory[key](z.unflatten(0, (b, t)), states.get(key))
                z = z.flatten(0, 1)
                if warm and i == 12:
                    return None, updated
            if i == 3:
                skip = z
                fine = z.transpose(1, 2).reshape(b * t, 128, h, w)
                z = self.down(fine).flatten(2).transpose(1, 2)
            elif i == 15:
                coarse = z.transpose(1, 2).reshape(b * t, 512, h // 2, w // 2)
                z = self.up(coarse).flatten(2).transpose(1, 2)
                z = self.fuse(torch.cat((z, skip), dim=-1))
        delta = self.head(z).transpose(1, 2).reshape(b, t, 4, h, w)
        return x.float() + delta.float(), updated

    def forward(self, history, target=None, *, n_frames=12):
        """W3S12 teacher forcing with targets, free rollout with history alone."""
        with torch.no_grad():
            _, states = self.forward_sequence(history[:, :-1], {}, warm=True)
        # Do not reuse detached low-precision weights from the warmup in training.
        if torch.is_grad_enabled():
            torch.clear_autocast_cache()
        current = history[:, -1:]
        if target is not None:
            inputs = torch.cat((current, target[:, :-1]), dim=1)
            return self.forward_sequence(inputs, states)[0]

        predictions = []
        for _ in range(n_frames):
            current, states = self.forward_sequence(current, states)
            predictions.append(current)
        return torch.cat(predictions, dim=1)


class LogPSDLoss(nn.Module):
    """Mean squared log-power error per frame, channel and radial ring."""

    def __init__(self, grid=48, eps=1e-6):
        super().__init__()
        if not math.isfinite(eps) or eps <= 0:
            raise ValueError("log_psd_eps must be finite and positive.")
        self.eps = eps
        f = torch.arange(grid)
        f = torch.minimum(f, grid - f).float()
        radius = (f[:, None].square() + f.square()).sqrt().long()
        # Full FFT: keep DC, exclude the Nyquist radius and corners.
        rings = (radius.flatten()[:, None] == torch.arange(grid // 2)).float()
        self.register_buffer("weights", rings / rings.sum(0), persistent=False)

    def log_spectrum(self, x):
        power = torch.fft.fft2(x.float(), norm="ortho").abs().square()
        return (power.flatten(-2) @ self.weights + self.eps).log()

    def forward(self, pred, truth):
        # A 48x48 FFT needs FP32. Keep the radial means in FP32 under BF16 too.
        with torch.autocast(device_type=pred.device.type, enabled=False):
            return F.mse_loss(self.log_spectrum(pred), self.log_spectrum(truth))


class DeterministicMeT(pl.LightningModule):
    """Teacher-forced latent loss and EMA validation. No noise or flow integration."""

    use_ema = True
    persistent_memory = True
    out_frames = 1

    def __init__(self, model_args, data_args):
        super().__init__()
        self.save_hyperparameters()
        if (data_args["in_frames"] != data_args["memory_warmup_steps"] + 1
                or data_args["out_frames"] != 1 or data_args["supervised_steps"] < 1):
            raise ValueError("det_swin_met needs warmup + 1 history frames and single-step supervision.")
        self.net = DualScaleSwinMeT(drop_path=model_args["drop_path_rate"])
        self.ema = copy.deepcopy(self.net).requires_grad_(False)
        self.ema_decay = model_args["ema_decay"]
        self.log_psd_weight = model_args.get("log_psd_weight", 0.0)
        if not math.isfinite(self.log_psd_weight) or self.log_psd_weight < 0:
            raise ValueError("log_psd_weight must be finite and nonnegative.")
        if self.log_psd_weight:
            self.log_psd = LogPSDLoss(eps=model_args.get("log_psd_eps", 1e-6))

    def warm_start_ema(self, path):
        """Seed both networks from a trained EMA, without restoring optimizer or counters."""
        source = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        hp = source["hyper_parameters"]
        data = hp["data_args"]
        if (hp["model_args"].get("backbone") != "det_swin_met"
                or data.get("include_val_test_in_train")
                or any(data.get(k) != self.hparams.data_args.get(k) for k in (
                    "in_frames", "out_frames", "memory_warmup_steps", "supervised_steps", "window_start_offset"))):
            raise ValueError("Expected a deterministic Swin-MeT checkpoint with the same forecast protocol.")
        ema = {k.removeprefix("ema."): v for k, v in source["state_dict"].items() if k.startswith("ema.")}
        self.net.load_state_dict(ema, strict=True)
        self.ema.load_state_dict(ema, strict=True)
        print(f"Warm start from EMA: {path} (epoch={source['epoch']}, step={source['global_step']})", flush=True)

    def on_load_checkpoint(self, checkpoint):
        saved = checkpoint["hyper_parameters"]["model_args"]
        if (saved.get("log_psd_weight", 0.0) != self.log_psd_weight
                or self.log_psd_weight and saved.get("log_psd_eps", 1e-6) != self.log_psd.eps):
            raise ValueError("Log PSD settings changed. Use warm_start_checkpoint for a new experiment.")

    def training_step(self, batch, batch_idx):
        history, truth = batch
        pred = self.net(history, truth)
        loss = F.mse_loss(pred, truth)
        if self.log_psd_weight:
            psd = self.log_psd(pred, truth)
            self.log("train_mse", loss, on_step=True, on_epoch=True, sync_dist=True)
            self.log("train_log_psd", psd, on_step=True, on_epoch=True, sync_dist=True)
            loss = loss + self.log_psd_weight * psd
        self.log("train_loss", loss, on_step=True, on_epoch=True, sync_dist=True)
        return loss

    def on_validation_epoch_start(self):
        self.val_errors = torch.zeros(2, dtype=torch.float64, device=self.device)

    def validation_step(self, batch, batch_idx):
        history, truth = batch
        pred = self.ema(history, truth)
        loss = F.mse_loss(pred, truth)
        if self.log_psd_weight:
            self.log("val_log_psd", self.log_psd(pred, truth), on_step=False, on_epoch=True, sync_dist=True)
        baseline = torch.cat((history[:, -1:], truth[:, :-1]), dim=1)
        self.val_errors.add_(torch.stack((loss, F.mse_loss(baseline, truth))).double(), alpha=len(history))
        self.log("val_loss", loss, on_step=False, on_epoch=True, sync_dist=True)
        return loss

    def on_validation_epoch_end(self):
        err, ref = self.trainer.strategy.reduce(self.val_errors, reduce_op="sum")
        if ref > 0:
            self.log("val_skill", 1 - err / ref, sync_dist=True)

    def configure_optimizers(self):
        args = self.hparams.model_args
        return torch.optim.AdamW(self.net.parameters(), lr=args["learning_rate"], weight_decay=args["weight_decay"])

    def optimizer_step(self, epoch, batch_idx, optimizer, optimizer_closure=None):
        super().optimizer_step(epoch, batch_idx, optimizer, optimizer_closure)
        with torch.no_grad():
            for avg, current in zip(self.ema.parameters(), self.net.parameters()):
                avg.lerp_(current, 1 - self.ema_decay)
