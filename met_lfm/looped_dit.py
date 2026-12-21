"""SEVIR latent velocity adaptation of OpenSenseNova/Looped-DiT.

Upstream looped_dit/model.py and diffusion.py at 18ad35c0e35857fd3de8ba2fa8be8e0ac27eb341.
MIT license and copyrights in Looped-DiT.LICENSE.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F


class RMSNorm(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        scale = torch.rsqrt(x.float().square().mean(dim=-1, keepdim=True) + 1e-6)
        return (x * scale * self.weight).to(x.dtype)


class SwiGLU(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        hidden = math.ceil((8 * dim / 3) / 8) * 8
        self.gate = nn.Linear(dim, hidden, bias=False)
        self.up = nn.Linear(dim, hidden, bias=False)
        self.down = nn.Linear(hidden, dim, bias=False)
        for layer in (self.gate, self.up, self.down):
            nn.init.xavier_uniform_(layer.weight)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))


def spatial_angles(grid, dim):
    y, x = torch.meshgrid(torch.arange(grid), torch.arange(grid), indexing="ij")
    freq = torch.exp(-math.log(10000) * torch.arange(dim // 4) / (dim // 4))
    return y.reshape(-1, 1) * freq, x.reshape(-1, 1) * freq


def apply_rope(x, rope):
    cos, sin = rope
    first, second = x.chunk(2, dim=-1)
    return x * cos + torch.cat((-second, first), dim=-1) * sin


def exclusive_self_attention(out, value):
    """XSA removes the component parallel to each token's own value, per head."""
    unit = F.normalize(value.float(), dim=-1)
    result = out.float() - (out.float() * unit).sum(dim=-1, keepdim=True) * unit
    return result.to(out.dtype)


class Stream(nn.Module):
    """One modality's projections and residual updates in a joint attention block."""

    def __init__(self, dim, update=True):
        super().__init__()
        self.qkv = nn.Sequential(RMSNorm(dim), nn.Linear(dim, 3 * dim))
        self.proj = nn.Linear(dim, dim) if update else None
        if update:
            self.mlp = nn.Sequential(RMSNorm(dim), SwiGLU(dim))

    def forward(self, x, attention):
        if self.proj is None:
            return x
        x = x + self.proj(attention)
        return x + self.mlp(x)


class RadarBlock(nn.Module):
    """History-only preamble or joint [history, noisy target] attention."""

    def __init__(self, dim, heads, *, joint=True, xsa=False, update_history=True):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.xsa = xsa
        self.history = Stream(dim, update_history)
        self.target = Stream(dim) if joint else None
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)

    def forward(self, history, target, rope):
        batch, length, dim = history.shape
        qkv = self.history.qkv(history)
        if self.target is not None:
            qkv = torch.cat((qkv, self.target.qkv(target)), dim=1)
        q, k, v = qkv.reshape(batch, -1, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4).unbind()
        cos, sin = (table.to(q.dtype) for table in rope)
        q = apply_rope(self.q_norm(q), (cos, sin))
        k = apply_rope(self.k_norm(k), (cos, sin))
        out = F.scaled_dot_product_attention(q, k, v)
        if self.xsa:
            out = exclusive_self_attention(out, v)
        out = out.transpose(1, 2).reshape(batch, -1, dim)
        history = self.history(history, out[:, :length])
        if self.target is not None:
            target = self.target(target, out[:, length:])
        return history, target


def patch_embed(channels, patch_size, dim, *, width=128):
    bottleneck = min(dim, width)
    layers = nn.Sequential(
        nn.Conv2d(channels, bottleneck, patch_size, stride=patch_size, bias=False),
        nn.Conv2d(bottleneck, dim, 1),
    )
    for layer in layers:
        nn.init.xavier_uniform_(layer.weight)
    nn.init.zeros_(layers[1].bias)
    return layers


class LoopedDiTVelocityNet(nn.Module):
    """Joint radar streams, a tied recurrent core and a shared velocity readout."""

    def __init__(
        self, in_frames: int, latent_size: int, patch_size: int, dim: int, num_heads: int,
        loop_split: tuple[int, int, int], num_loops: int, use_xsa: bool, out_frames: int = 1,
    ):
        super().__init__()
        if min(in_frames, out_frames, latent_size, patch_size, dim, num_heads, num_loops) < 1:
            raise ValueError("Frame count, dimensions and num_loops must be positive.")
        if latent_size % patch_size or dim % (4 * num_heads):
            raise ValueError("patch_size must divide latent_size and head_dim must be divisible by 4.")
        if len(loop_split) != 3 or min(loop_split) < 1:
            raise ValueError("loop_split requires three positive depths for pre, core and post.")
        self.in_frames = in_frames
        self.out_frames = out_frames
        self.latent_size = latent_size
        self.patch_size = patch_size
        self.grid = latent_size // patch_size
        self.num_loops = num_loops

        # Ordered frames occupy separate input channels at each spatial location.
        self.history_embed = patch_embed(4 * in_frames, patch_size, dim)
        # One spatial token covers every lead. A 12-frame 2x2 patch has 192 values,
        # so avoid squeezing its independent noise through the single-frame 128-wide stem.
        target_patch = 4 * out_frames * patch_size**2
        width = max(128, target_patch) if out_frames > 1 else 128
        self.target_embed = patch_embed(4 * out_frames, patch_size, dim, width=width)
        half = dim // 2
        self.register_buffer("frequencies", torch.exp(-math.log(10000) * torch.arange(half) / half),
                             persistent=False)
        self.time_embed = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        y, x = spatial_angles(self.grid, dim)
        self.register_buffer("position", torch.cat((x.sin(), x.cos(), y.sin(), y.cos()), dim=-1),
                             persistent=False)
        # The history and target grids have identical physical patch coordinates.
        y, x = spatial_angles(self.grid, dim // num_heads)
        angles = torch.cat((y, x, y, x), dim=-1).repeat(2, 1)
        self.register_buffer("rope", torch.stack((angles.cos(), angles.sin())), persistent=False)

        pre, core, post = loop_split
        self.preamble = nn.ModuleList(RadarBlock(dim, num_heads, joint=False) for _ in range(2))
        self.pre = nn.ModuleList(RadarBlock(dim, num_heads) for _ in range(pre))
        self.core = nn.ModuleList(RadarBlock(dim, num_heads, xsa=use_xsa) for _ in range(core))
        self.post = nn.ModuleList(
            RadarBlock(dim, num_heads, update_history=i < post - 1) for i in range(post)
        )
        self.head = nn.Sequential(RMSNorm(dim), nn.Linear(dim, target_patch))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def encode_history(self, history: torch.Tensor) -> torch.Tensor:
        expected = (self.in_frames, 4, self.latent_size, self.latent_size)
        if history.shape[1:] != expected:
            raise ValueError(f"Expected history shape [B, {expected}], got {tuple(history.shape)}.")
        tokens = self.history_embed(history.flatten(1, 2)).flatten(2).transpose(1, 2)
        tokens = tokens + self.position.to(tokens.dtype)
        for block in self.preamble:
            tokens, _ = block(tokens, None, self.rope[:, :tokens.shape[1]])
        return tokens

    def _decode(self, history, target):
        for block in self.post:
            history, target = block(history, target, self.rope)
        p, g = self.patch_size, self.grid
        patches = self.head(target).reshape(target.shape[0], g, g, p, p, self.out_frames, 4)
        frames = patches.permute(0, 5, 6, 1, 3, 2, 4).reshape(
            target.shape[0], self.out_frames, 4, g * p, g * p
        )
        return (frames[:, 0] if self.out_frames == 1 else frames).float()

    def predict_velocity(self, x_s, flow_time, prefix, *, return_exits=False):
        if self.out_frames > 1:
            x_s = x_s.flatten(1, 2)  # [B,T,4,H,W] -> [B,4*T,H,W] in forecast order
        target = self.target_embed(x_s).flatten(2).transpose(1, 2)
        angles = 1000.0 * flow_time.float()[:, None] * self.frequencies.float()
        time = self.time_embed(torch.cat((angles.cos(), angles.sin()), dim=-1).to(target.dtype))
        target = target + self.position.to(target.dtype) + time[:, None].to(target.dtype)
        history = prefix
        for block in self.pre:
            history, target = block(history, target, self.rope)

        exits = []
        for iteration in range(self.num_loops):
            for block in self.core:
                history, target = block(history, target, self.rope)
            # Readouts never replace either stream in the recurrence.
            if return_exits or iteration == self.num_loops - 1:
                exits.append(self._decode(history, target))
        return exits if return_exits else exits[-1]

    def forward(self, history, x_s, flow_time, *, return_exits=False):
        return self.predict_velocity(x_s, flow_time, self.encode_history(history), return_exits=return_exits)
