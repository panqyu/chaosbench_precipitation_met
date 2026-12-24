"""SEVIR IN6 baselines. Pixel models consume VIL in [0, 1]."""

import math

import lightning.pytorch as pl
import torch
from torch import nn
from torch.nn import functional as F

from met_lfm.data import build_dataset
from met_lfm.metrics import THRESHOLDS


PIXEL_MODELS = ("convlstm_2015", "simvp", "earthformer")


def pixel_training_data(data, split):
    # MeT uses the IDs in the precomputed store. Raw VIL and latents can have
    # different ordering and filtering. Match by ID, never by array position.
    reference = build_dataset(data, split, latents=True, forecast_frames=data["out_frames"])
    pixels = build_dataset(dict(data, vil_missing_threshold=1.0), split, latents=False)
    indices = {(kind, event): index for kind, event, index, _ in pixels.windows}
    pixels.windows = [(kind, event, indices[kind, event], start)
                      for kind, event, _, start in reference.windows]
    pixels.num_events = reference.num_events
    return pixels


class ConvLSTM2015Cell(nn.Module):
    """Shi et al. (2015), Eq. 3. Peepholes are shared across spatial locations."""

    def __init__(self, inputs):
        super().__init__()
        self.gates = nn.Conv2d(inputs + 64, 4 * 64, 3, padding=1)
        self.peepholes = nn.Parameter(torch.zeros(3, 64, 1, 1))

    def forward(self, x, state):
        if state is None:
            hidden = cell = x.new_zeros(len(x), 64, *x.shape[-2:])
        else:
            hidden, cell = state
        z = hidden if x is None else torch.cat((x, hidden), dim=1)
        i, f, g, o = self.gates(z).chunk(4, dim=1)
        wi, wf, wo = self.peepholes.unbind()
        cell = (f + wf * cell).sigmoid() * cell + (i + wi * cell).sigmoid() * g.tanh()
        hidden = (o + wo * cell).sigmoid() * cell.tanh()
        return hidden, cell


class ConvLSTM2015(nn.Module):
    """Radar encoder/forecaster (Fig. 3 and Sec. 4.2). Outputs logits for BCE."""

    def __init__(self, leads):
        super().__init__()
        self.leads = leads
        self.encoder = nn.ModuleList([ConvLSTM2015Cell(4), ConvLSTM2015Cell(64)])
        self.forecaster = nn.ModuleList([ConvLSTM2015Cell(0), ConvLSTM2015Cell(64)])
        self.readout = nn.Conv2d(128, 4, 1)

    def forward(self, history):
        lower = upper = None
        for x in F.pixel_unshuffle(history, 2).unbind(1):
            lower = self.encoder[0](x, lower)
            upper = self.encoder[1](lower[0], upper)
        # Both (h, c) pairs initialize the forecaster. No predicted image is fed back.
        logits = []
        for _ in range(self.leads):
            lower = self.forecaster[0](None, lower)
            upper = self.forecaster[1](lower[0], upper)
            logits.append(self.readout(torch.cat((lower[0], upper[0]), dim=1)))
        return F.pixel_shuffle(torch.stack(logits, dim=1), 2)


def earthformer(history, leads):
    from met_lfm._upstream.earthformer.cuboid_transformer.cuboid_transformer import CuboidTransformerModel

    # Upstream earthformer_sevir_v1.yaml, with the IN6 context length.
    return CuboidTransformerModel(
        input_shape=(history, 384, 384, 1), target_shape=(leads, 384, 384, 1),
        base_units=128, enc_depth=[1, 1], dec_depth=[1, 1], num_heads=4,
        enc_attn_patterns=["axial"] * 2, dec_self_attn_patterns=["axial"] * 2,
        dec_cross_attn_patterns=["cross_1x1"] * 2, num_global_vectors=8,
        use_dec_self_global=False, use_dec_cross_global=False, use_global_vector_ffn=False,
        use_global_self_attn=True, separate_global_qkv=True, z_init_method="zeros",
        initial_downsample_type="stack_conv", initial_downsample_stack_conv_num_layers=3,
        initial_downsample_stack_conv_dim_list=[16, 64, 128],
        initial_downsample_stack_conv_downscale_list=[3, 2, 2],
        initial_downsample_stack_conv_num_conv_list=[2, 2, 2],
        attn_drop=0.1, proj_drop=0.1, ffn_drop=0.1, ffn_activation="gelu",
        padding_type="zeros", pos_embed_type="t+h+w", checkpoint_level=0,
    )


class PixelForecast(pl.LightningModule):
    def __init__(self, model_args, data_args, monitor_metric="val_loss"):
        super().__init__()
        self.save_hyperparameters()
        self.backbone = model_args["backbone"]
        self.out_frames = data_args["out_frames"]
        history = data_args["in_frames"]
        if self.backbone == "convlstm_2015":
            self.net = ConvLSTM2015(self.out_frames)
        elif self.backbone == "simvp":
            from met_lfm._upstream.simvp.model import SimVP

            self.net = SimVP((history, 1, 384, 384), **model_args["simvp_args"])
        elif self.backbone == "earthformer":
            self.net = earthformer(history, self.out_frames)
        else:
            raise ValueError(f"Unknown pixel baseline: {self.backbone}")

    def forward(self, history):
        if self.backbone == "convlstm_2015":
            return self.net(history).float().sigmoid()
        if self.backbone == "earthformer":
            return self.net(history.movedim(2, -1).contiguous()).movedim(-1, 2)
        if self.backbone == "simvp":
            # One SimVP block predicts as many frames as it reads. Backprop through both blocks.
            blocks = []
            for _ in range(math.ceil(self.out_frames / history.shape[1])):
                history = self.net(history.contiguous())
                blocks.append(history)
            return torch.cat(blocks, dim=1)[:, :self.out_frames]
        return self.net(history)

    def _loss(self, batch, name):
        history, target = batch
        if name == "train_loss" and self.backbone == "convlstm_2015":
            loss = F.binary_cross_entropy_with_logits(self.net(history).float(), target.float())
        else:
            prediction = self(history).float()
            loss = F.mse_loss(prediction, target.float())
            if name == "val_loss" and self.hparams.monitor_metric == "val_csi":
                self._update_csi(prediction, target)
        self.log(name, loss, on_step=name == "train_loss", on_epoch=True, sync_dist=True)
        return loss

    def training_step(self, batch, batch_idx):
        return self._loss(batch, "train_loss")

    def validation_step(self, batch, batch_idx):
        return self._loss(batch, "val_loss")

    def on_validation_epoch_start(self):
        if self.hparams.monitor_metric == "val_csi":
            self.csi_counts = torch.zeros(2, len(THRESHOLDS), dtype=torch.long, device=self.device)

    @torch.no_grad()
    def _update_csi(self, prediction, target):
        # Official Earthformer SEVIR mode 0 pools all windows and leads before taking ratios.
        pred, truth = prediction * 255, target * 255
        for i, threshold in enumerate(THRESHOLDS):
            p, t = pred >= threshold, truth >= threshold
            self.csi_counts[0, i] += (p & t).sum()
            self.csi_counts[1, i] += (p | t).sum()

    def on_validation_epoch_end(self):
        if self.hparams.monitor_metric == "val_csi":
            counts = self.all_gather(self.csi_counts).reshape(-1, 2, len(THRESHOLDS)).sum(0)
            csi = (counts[0] / (counts[1] + 1e-4)).mean()
            self.log("val_csi", csi, on_epoch=True)

    def configure_optimizers(self):
        args = self.hparams.model_args
        if self.backbone == "convlstm_2015":
            return torch.optim.RMSprop(self.parameters(), lr=args["learning_rate"], alpha=0.9)
        if self.backbone == "simvp":
            optimizer = torch.optim.Adam(self.parameters(), lr=args["learning_rate"])
            scheduler = torch.optim.lr_scheduler.OneCycleLR(
                optimizer, max_lr=args["learning_rate"], total_steps=self.trainer.estimated_stepping_batches
            )
            return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "step"}}
        optimizer = torch.optim.AdamW(self.parameters(), lr=args["learning_rate"], weight_decay=0.0)
        return cosine_schedule(optimizer, self.trainer.estimated_stepping_batches,
                               warmup=0.2, start=0., minimum=0.001)


def cosine_schedule(optimizer, total, *, warmup, start, minimum):
    def factor(step):
        progress = step / total
        if progress < warmup:
            return start + (1 - start) * progress / warmup
        return minimum + (1 - minimum) * (1 + math.cos(math.pi * (progress - warmup) / (1 - warmup))) / 2

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, factor)
    return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "step"}}
