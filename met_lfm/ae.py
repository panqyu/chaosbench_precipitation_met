"""Frozen FlowCast SEVIR autoencoder and pixel/latent conversion."""

from pathlib import Path

import torch


def load_autoencoder(checkpoint, device):
    from diffusers import AutoencoderKL

    path = Path(checkpoint)
    if not path.is_file():
        raise FileNotFoundError(f"FlowCast autoencoder checkpoint not found: {path}")
    weights = torch.load(path, map_location="cpu", weights_only=True)
    weights = weights.get("model_state_dict", weights.get("state_dict", weights))
    weights = {key.removeprefix("module.").removeprefix("vae."): value
               for key, value in weights.items()}

    autoencoder = AutoencoderKL(
        in_channels=1,
        out_channels=1,
        latent_channels=4,
        block_out_channels=(128, 256, 512, 512),
        down_block_types=("DownEncoderBlock2D",) * 4,
        up_block_types=("UpDecoderBlock2D",) * 4,
        layers_per_block=2,
        norm_num_groups=32,
        act_fn="silu",
    )
    autoencoder.load_state_dict(weights)
    return autoencoder.eval().requires_grad_(False).to(device)


@torch.no_grad()
def encode_frames(ae, pixels, mean, std, *, chunk_size=4):
    """Encode VIL in [0, 1] with the posterior mode and normalize latents."""
    param = next(ae.parameters())
    frames = pixels.reshape(-1, *pixels.shape[-3:])
    with torch.autocast(param.device.type, enabled=False):
        latents = torch.cat([
            ae.encode(chunk.to(param)).latent_dist.mode().float()
            for chunk in frames.split(chunk_size)
        ])
    latents = (latents - mean) / std
    return latents.reshape(*pixels.shape[:-3], *latents.shape[-3:])


@torch.no_grad()
def decode_frames(ae, normalized_latents, mean, std, *, chunk_size=4):
    """Undo latent normalization and decode VIL in [0, 1]."""
    param = next(ae.parameters())
    latents = normalized_latents.reshape(-1, *normalized_latents.shape[-3:])
    with torch.autocast(param.device.type, enabled=False):
        pixels = torch.cat([
            ae.decode((chunk.float() * std + mean).to(param)).sample.float().clamp_(0, 1)
            for chunk in latents.split(chunk_size)
        ])
    return pixels.reshape(*normalized_latents.shape[:-3], *pixels.shape[-3:])
