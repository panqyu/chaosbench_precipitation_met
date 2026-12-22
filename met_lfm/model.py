"""Conditional flow matching for single-frame and joint SEVIR forecasts."""

import copy
import math
import random
from functools import partial
from pathlib import Path

import lightning.pytorch as pl
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from met_lfm.config import rollout_schedule
from met_lfm.looped_dit import LoopedDiTVelocityNet


@torch.no_grad()
def c2ot_noise(history, target, noise, weight):
    """C²OT (Cheng et al., ICCV 2025, Eqs. 10, 12), within one rank's microbatch."""
    from scipy.optimize import linear_sum_assignment

    # Row i keeps (history_i, target_i). Column j offers noise_j with history_j.
    # Use the squared distance sum, not the per-pixel mean, to set the cost scale.
    with torch.autocast(device_type=target.device.type, enabled=False):
        conditions = F.normalize(history.float().flatten(1), dim=1)
        penalty = (1 - conditions @ conditions.T).clamp_min_(0)
        penalty.fill_diagonal_(0)
        cost = torch.cdist(target.float().flatten(1), noise.float().flatten(1)).square_()
        cost.add_(penalty, alpha=weight)
    _, columns = linear_sum_assignment(cost.cpu().numpy())
    return noise.index_select(0, torch.as_tensor(columns, device=noise.device))


def fourier_ap_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    pred_fft = torch.fft.fft2(pred.float(), norm="ortho")
    target_fft = torch.fft.fft2(target.float(), norm="ortho")
    amplitude = (pred_fft.abs() - target_fft.abs()).abs().mean()
    phase = pred_fft.angle() - target_fft.angle()
    return amplitude * (1 + torch.atan2(phase.sin(), phase.cos()).abs().mean())


class SpatialBlock(nn.Module):
    """Pre-normalized ViT block with attention confined to one frame."""

    def __init__(self, dim: int, num_heads: int, grid: int = 0, window_size: int = 0,
                 shift_size: int = 0, drop_path: float = 0.0):
        super().__init__()
        self.drop_path = drop_path
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.window_size = window_size
        self.shift_size = shift_size
        if window_size:
            # Clip shifted windows at the frame edges instead of wrapping and masking.
            # Group equal lengths so each SDPA call sees only real tokens, without padding.
            positions = torch.arange(grid**2).reshape(grid, grid)
            starts = range(shift_size - window_size if shift_size else 0, grid, window_size)
            groups = {}
            for y in starts:
                for x in starts:
                    ids = positions[max(y, 0):y + window_size, max(x, 0):x + window_size].flatten()
                    groups.setdefault(ids.numel(), []).append(ids)
            self.lengths = tuple(groups)
            self.splits = tuple(length * len(group) for length, group in groups.items())
            order = torch.cat([ids for group in groups.values() for ids in group])
            self.register_buffer("order", order, persistent=False)
            self.register_buffer("restore", order.argsort(), persistent=False)
        self.attention_norm = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.attention_out = nn.Linear(dim, dim)
        self.mlp = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, 4 * dim),
            nn.GELU(),
            nn.Linear(4 * dim, dim),
        )

    def _attend(self, tokens: torch.Tensor, length: int) -> torch.Tensor:
        q, k, v = self.qkv(tokens).reshape(
            -1, length, 3, self.num_heads, self.head_dim
        ).permute(2, 0, 3, 1, 4).unbind()
        spatial = F.scaled_dot_product_attention(q, k, v)
        return spatial.transpose(1, 2).reshape_as(tokens)

    def _drop_path(self, branch: torch.Tensor, frames: int) -> torch.Tensor:
        if not self.training or not self.drop_path:
            return branch
        # Flattened [B*T, N, C]. Share one draw across a sample's frames and patches.
        keep = 1.0 - self.drop_path
        mask = branch.new_empty((branch.shape[0] // frames, 1, 1, 1)).bernoulli_(keep)
        return (branch.unflatten(0, (-1, frames)) * mask.div_(keep)).flatten(0, 1)

    def forward(self, tokens: torch.Tensor, frames: int = 1) -> torch.Tensor:
        norm = self.attention_norm(tokens)
        if self.window_size:
            windows = [
                self._attend(norm.index_select(1, ids), length)
                for ids, length in zip(self.order.split(self.splits), self.lengths)
            ]
            # TokenMemory must always see the original row-major patch positions.
            spatial = torch.cat(windows, dim=1).index_select(1, self.restore)
        else:
            spatial = self._attend(norm, tokens.shape[1])
        tokens = tokens + self._drop_path(self.attention_out(spatial), frames)
        return tokens + self._drop_path(self.mlp(tokens), frames)


class TokenMemory(nn.Module):
    """One GRU per depth, shared across spatial positions and time."""

    def __init__(self, dim: int, memory_dim: int):
        super().__init__()
        self.input_norm = nn.LayerNorm(dim)
        self.gru = nn.GRU(dim, memory_dim, batch_first=True)
        self.state_norm = nn.LayerNorm(memory_dim)
        self.readout = nn.Linear(memory_dim, dim)
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)

    def forward(
        self, tokens: torch.Tensor, state: torch.Tensor | None, *, all_states=False
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch, time, patches, dim = tokens.shape
        sequences = self.input_norm(tokens).transpose(1, 2).reshape(batch * patches, time, dim)
        history, state = self._recur(sequences, state)
        memory = self.readout(self.state_norm(history))
        memory = memory.reshape(batch, patches, time, dim).transpose(1, 2)
        if all_states:
            # Each raw h_t initializes its own one-step query, in (batch, time, patch) order.
            states = history.reshape(batch, patches, time, -1).transpose(1, 2)
            state = states.reshape(1, batch * time * patches, -1)
        return tokens + memory, state

    def _recur(self, sequences, state):
        return self.gru(sequences, state)


class MotionAwareTokenMemory(TokenMemory):
    """Align the previous token grid before each causal history update."""

    def __init__(self, dim: int, memory_dim: int, grid: int):
        super().__init__(dim, memory_dim)
        self.grid = grid
        axis = (torch.arange(grid, dtype=torch.float32) + 0.5) * (2 / grid) - 1
        y, x = torch.meshgrid(axis, axis, indexing="ij")
        self.register_buffer("centers", torch.stack((x, y), dim=-1), persistent=False)
        self.offset = nn.Sequential(
            nn.Conv2d(dim + memory_dim, 64, 1), nn.SiLU(), nn.Conv2d(64, 2, 3, padding=1)
        )
        # Start with the unshifted GRU. The gate is shared across channels at each token.
        nn.init.zeros_(self.offset[-1].weight)
        nn.init.zeros_(self.offset[-1].bias)
        self.gate = nn.Conv2d(dim + 2 * memory_dim, 1, 1)

    def _fuse(self, current, state):
        n = self.grid
        x = current.reshape(-1, n, n, self.gru.input_size).permute(0, 3, 1, 2)
        prev = state.reshape(-1, n, n, self.gru.hidden_size).permute(0, 3, 1, 2)
        features = torch.cat((x, prev), dim=1)
        # Backward sampling offsets (dx, dy) in token units, at most two per axis.
        # Keep sub-token coordinates and interpolation in FP32 under BF16 autocast.
        delta = 2 * self.offset(features).permute(0, 2, 3, 1).float().tanh()
        coords = self.centers + delta * (2 / n)
        aligned = F.grid_sample(prev.float(), coords, mode="bilinear", padding_mode="border",
                                align_corners=False)
        gate = self.gate(torch.cat((features, aligned.to(features.dtype)), dim=1)).float().sigmoid()
        # cuDNN can return FP16 states under autocast. Reduce the gate gradient across
        # channels in FP32 before rounding, otherwise small displacements lose it.
        fused = torch.lerp(prev.float(), aligned, gate).to(prev.dtype)
        return fused.permute(0, 2, 3, 1).reshape_as(state).contiguous()

    def _recur(self, sequences, state):
        # A supplied prefix is read by the noisy target. Never estimate motion from it.
        if state is not None:
            return self.gru(sequences, state)
        outputs = []
        for frame in sequences.split(1, dim=1):
            if state is not None:
                state = self._fuse(frame[:, 0], state)
            output, state = self.gru(frame, state)
            outputs.append(output)
        return torch.cat(outputs, dim=1), state


class MeTVelocityNet(nn.Module):
    """Process the observed prefix and one noisy continuation with shared weights."""

    def __init__(
        self,
        in_frames: int,
        latent_size: int,
        patch_size: int,
        dim: int,
        depth: int,
        num_heads: int,
        memory_layers: tuple[int, ...],
        memory_dim: int,
        window_size: int | list[int] = 0,
        shift_size: int | list[int] = 0,
        drop_path_rate: float = 0.0,
        motion_aware_gru: bool = False,
        persistent_memory: bool = False,
    ):
        super().__init__()
        if not 0 <= drop_path_rate < 1:
            raise ValueError("drop_path_rate must be in [0, 1).")
        if min(in_frames, latent_size, patch_size, dim, depth, num_heads, memory_dim) < 1:
            raise ValueError("Frame count and MeT dimensions must be positive.")
        if latent_size % patch_size or dim % num_heads:
            raise ValueError("patch_size must divide latent_size and num_heads must divide dim.")
        if dim < 2:
            raise ValueError("dim must be at least 2 for the flow-time embedding.")
        if not memory_layers or tuple(sorted(set(memory_layers))) != memory_layers:
            raise ValueError("memory_layers must be non-empty, unique, and increasing.")
        if memory_layers[0] < 1 or memory_layers[-1] > depth:
            raise ValueError("memory_layers uses one-based spatial block indices within depth.")

        self.in_frames = in_frames
        self.latent_size = latent_size
        self.patch_size = patch_size
        self.patch_grid = latent_size // patch_size
        # Each memory update ends a stage. The last stage feeds the velocity head.
        ends = (*memory_layers, depth) if memory_layers[-1] < depth else memory_layers
        if type(window_size) is int and type(shift_size) is int:
            window_size = [window_size] * len(ends)
            shift_size = [shift_size] * len(ends)
        if (not isinstance(window_size, list) or not isinstance(shift_size, list)
                or len(window_size) != len(ends) or len(shift_size) != len(ends)):
            raise ValueError("Provide window_size and shift_size as two integers or one pair per stage.")
        windows = []
        for end, window, shift in zip(ends, window_size, shift_size):
            if type(window) is not int or window < 0 or (window and self.patch_grid % window):
                raise ValueError("window_size must be zero or a positive divisor of the patch grid.")
            if type(shift) is not int or shift < 0 or (shift and shift >= window):
                raise ValueError("shift_size must be zero for global attention or in [0, window_size).")
            windows.extend([(window, shift)] * (end - len(windows)))
        self.dim = dim
        self.memory_layers = memory_layers

        patches = self.patch_grid**2
        self.patch_embed = nn.Linear(4 * patch_size**2, dim)
        self.spatial_embed = nn.Parameter(torch.empty(1, 1, patches, dim))
        self.persistent_memory = persistent_memory
        # A stream has no fixed window index. Use one clean and one noisy role.
        self.frame_embed = nn.Parameter(torch.empty(1, 2 if persistent_memory else in_frames + 1, 1, dim))
        nn.init.trunc_normal_(self.spatial_embed, std=0.02)
        nn.init.trunc_normal_(self.frame_embed, std=0.02)

        half = dim // 2
        frequencies = torch.exp(-math.log(10000) * torch.arange(half) / half)
        self.register_buffer("flow_frequencies", frequencies, persistent=False)
        self.flow_embed = nn.Sequential(nn.Linear(2 * half, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.blocks = nn.ModuleList(
            SpatialBlock(dim, num_heads, self.patch_grid, window, shift if i % 2 else 0,
                         drop_path=drop_path_rate * (i / max(1, depth - 1)))
            for i, (window, shift) in enumerate(windows)
        )
        if type(motion_aware_gru) is not bool:
            raise ValueError("motion_aware_gru must be a boolean.")
        self.memory = nn.ModuleDict({
            str(layer): MotionAwareTokenMemory(dim, memory_dim, self.patch_grid) if motion_aware_gru
            else TokenMemory(dim, memory_dim)
            for layer in memory_layers
        })
        self.velocity_head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 4 * patch_size**2))

    def _embed_frames(self, frames: torch.Tensor, start: int) -> torch.Tensor:
        batch, time = frames.shape[:2]
        grid, size = self.patch_grid, self.patch_size
        patches = frames.reshape(batch, time, 4, grid, size, grid, size)
        patches = patches.permute(0, 1, 3, 5, 2, 4, 6)
        tokens = self.patch_embed(patches.reshape(batch, time, grid**2, 4 * size**2))
        spatial = self.spatial_embed.to(dtype=tokens.dtype)
        if self.persistent_memory:
            frame = self.frame_embed[:, 1:] if start else self.frame_embed[:, :1]
        else:
            frame = self.frame_embed[:, start:start + time]
        frame = frame.to(dtype=tokens.dtype)
        return tokens + spatial + frame

    def _run_blocks(
        self, tokens: torch.Tensor, prefix: tuple[torch.Tensor, ...] | None = None, *,
        target=False, all_states=False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        states = []
        for layer, spatial in enumerate(self.blocks, start=1):
            tokens = spatial(tokens.flatten(0, 1), frames=tokens.shape[1]).reshape_as(tokens)
            key = str(layer)
            if key in self.memory:
                state = None if prefix is None else prefix[len(states)]
                tokens, state = self.memory[key](tokens, state, all_states=all_states)
                states.append(state)
            if not target and layer == self.memory_layers[-1]:
                break
        return tokens, tuple(states)

    def encode_history(self, history: torch.Tensor) -> tuple[torch.Tensor, ...]:
        expected = (self.in_frames, 4, self.latent_size, self.latent_size)
        if history.ndim != 5 or history.shape[1:] != expected:
            raise ValueError(f"Expected history shape [B, {expected}], got {tuple(history.shape)}.")
        _, prefix = self._run_blocks(self._embed_frames(history, start=0))
        return prefix

    def advance_memory(self, frame, prefix):
        """Commit one completed latent, never the intermediate Euler states."""
        _, states = self._run_blocks(self._embed_frames(frame[:, None], start=0), prefix)
        return states

    def predict_transitions(self, history, x_s, flow_time, *, warmup_steps=0):
        """Teacher forcing: the query for frame t+1 sees clean frames through t only."""
        prefix = None
        if warmup_steps:
            # Keep both GRU states, but discard detached BF16 weight casts before supervision.
            with torch.no_grad():
                _, prefix = self._run_blocks(self._embed_frames(history[:, :warmup_steps], start=0))
            torch.clear_autocast_cache()
            history = history[:, warmup_steps:]
        _, prefixes = self._run_blocks(self._embed_frames(history, start=0), prefix, all_states=True)
        return self.predict_velocity(x_s, flow_time, prefixes)

    def predict_velocity(
        self, x_s: torch.Tensor, flow_time: torch.Tensor, prefix: tuple[torch.Tensor, ...]
    ) -> torch.Tensor:
        batch = x_s.shape[0]
        tokens = self._embed_frames(x_s[:, None], start=self.in_frames)
        angles = 1000.0 * flow_time.float()[:, None] * self.flow_frequencies.float()
        time_features = torch.cat((angles.cos(), angles.sin()), dim=-1)
        time_embed = self.flow_embed(time_features.to(dtype=self.flow_embed[0].weight.dtype))
        tokens, _ = self._run_blocks(tokens + time_embed[:, None, None].to(tokens.dtype), prefix, target=True)

        patches = self.velocity_head(tokens[:, 0])
        grid, size = self.patch_grid, self.patch_size
        frames = patches.reshape(batch, grid, grid, 4, size, size)
        return frames.permute(0, 3, 1, 4, 2, 5).reshape(batch, 4, self.latent_size, self.latent_size)

    def forward(self, history: torch.Tensor, x_s: torch.Tensor, flow_time: torch.Tensor) -> torch.Tensor:
        return self.predict_velocity(x_s, flow_time, self.encode_history(history))


class MeTLFM(pl.LightningModule):
    """Learn a conditional flow over one frame or a block of future latents."""

    def __init__(self, model_args: dict, data_args: dict):
        super().__init__()
        self.save_hyperparameters()
        self.in_frames = int(data_args.get("in_frames", 13))
        self.out_frames = data_args.get("out_frames", 1)
        if type(self.out_frames) is not int or self.out_frames < 1:
            raise ValueError("data_args.out_frames must be a positive integer.")
        self.latent_size = int(model_args.get("latent_size", 48))
        self.fm_sigma = float(model_args.get("fm_sigma", 0.01))
        self.sample_steps = int(model_args.get("sample_steps", 10))
        self.learning_rate = float(model_args.get("learning_rate", 1e-4))
        self.weight_decay = float(model_args.get("weight_decay", 1e-4))
        self.use_ema = bool(model_args.get("use_ema", True))
        self.ema_decay = float(model_args.get("ema_decay", 0.999))
        if self.fm_sigma < 0 or self.sample_steps < 1 or not 0 <= self.ema_decay < 1:
            raise ValueError("Expected fm_sigma >= 0, sample_steps >= 1, and 0 <= ema_decay < 1.")

        backbone = model_args.get("backbone", "met")
        self.persistent_memory = model_args.get("persistent_memory", False)
        if type(self.persistent_memory) is not bool:
            raise ValueError("persistent_memory must be a boolean.")
        self.memory_warmup_steps = data_args.get("memory_warmup_steps", 0)
        self.supervised_steps = data_args.get("supervised_steps")
        if "memory_warmup_steps" in data_args or "supervised_steps" in data_args:
            if (not self.persistent_memory or type(self.memory_warmup_steps) is not int
                    or self.memory_warmup_steps < 1 or type(self.supervised_steps) is not int
                    or self.supervised_steps < 1):
                raise ValueError("Expected persistent_memory with positive memory_warmup_steps and supervised_steps.")
        if backbone != "met" and model_args.get("motion_aware_gru"):
            raise ValueError("motion_aware_gru requires the MeT backbone.")
        self.c2ot_weight = float(model_args.get("c2ot_weight", 0))
        if not math.isfinite(self.c2ot_weight) or self.c2ot_weight < 0:
            raise ValueError("c2ot_weight must be finite and nonnegative.")
        if self.c2ot_weight and backbone != "met":
            raise ValueError("C²OT requires the MeT backbone.")
        self.fourier_ap_weight = float(model_args.get("fourier_ap_weight", 0))
        self.rollout_weight = float(model_args.get("rollout_weight", 0))
        self.rollout_steps, self.rollout_probs = rollout_schedule(model_args)
        if self.persistent_memory and (backbone != "met" or self.rollout_steps or self.rollout_weight
                                       or self.fourier_ap_weight or self.c2ot_weight or model_args.get("motion_aware_gru")):
            raise ValueError("persistent_memory requires plain MeT with per-transition FM supervision.")
        self.base_seed = 42
        weights = (self.fourier_ap_weight, self.rollout_weight)
        if not all(math.isfinite(w) and w >= 0 for w in weights):
            raise ValueError("Auxiliary loss weights must be finite and nonnegative.")
        if backbone != "met" and any(weights):
            raise ValueError("Fourier AP and two-step rollout training require the MeT backbone.")
        common = dict(
            in_frames=self.in_frames,
            latent_size=self.latent_size,
            patch_size=int(model_args.get("patch_size", 2)),
            dim=int(model_args.get("dim", 192)),
            num_heads=int(model_args.get("num_heads", 6)),
        )
        self.deep_supervision = False
        if backbone == "met":
            if self.out_frames != 1:
                raise ValueError("MeT requires data_args.out_frames = 1.")
            self.velocity = MeTVelocityNet(
                **common,
                depth=int(model_args.get("depth", 6)),
                memory_layers=tuple(model_args.get("memory_layers", [2, 4])),
                memory_dim=int(model_args.get("memory_dim", 96)),
                window_size=model_args.get("window_size", 0),
                shift_size=model_args.get("shift_size", 0),
                drop_path_rate=float(model_args.get("drop_path_rate", 0.0)),
                motion_aware_gru=model_args.get("motion_aware_gru", False),
                persistent_memory=self.persistent_memory,
            )
        elif backbone == "looped_dit":
            self.velocity = LoopedDiTVelocityNet(
                **common,
                out_frames=self.out_frames,
                loop_split=tuple(model_args.get("loop_split", [2, 2, 2])),
                num_loops=int(model_args.get("num_loops", 4)),
                use_xsa=bool(model_args.get("use_xsa", True)),
            )
            self.deep_supervision = model_args.get("deep_supervision", True) and self.velocity.num_loops > 1
        else:
            raise ValueError(f"Unknown velocity backbone: {backbone}")
        self.ema = copy.deepcopy(self.velocity).requires_grad_(False) if self.use_ema else None

    def forward(self, history: torch.Tensor, x_s: torch.Tensor, flow_time: torch.Tensor) -> torch.Tensor:
        return self.velocity(history, x_s, flow_time)

    def _flow_step(self, history, target, velocity, *, supervise_exits=False, recompute=False, train_cfm=False):
        """One flow time per example, shared by all leads in the target block."""
        noise = torch.randn_like(target)
        if train_cfm and self.c2ot_weight and len(target) > 1:
            noise = c2ot_noise(history, target, noise, self.c2ot_weight)
        time = torch.rand(target.shape[0], device=target.device)
        weight = time.to(target.dtype).view(target.shape[0], *([1] * (target.ndim - 1)))
        x_s = torch.lerp(noise, target, weight)
        if self.fm_sigma > 0:
            x_s = x_s + self.fm_sigma * torch.randn_like(x_s)
        v_target = (target - noise).float()
        if supervise_exits:
            predictions = velocity(history, x_s, time, return_exits=True)
            losses = [F.mse_loss(v.float(), v_target) for v in predictions]
            # Upstream final_plus_mean. Validation always scores the last exit alone.
            return losses[-1] + torch.stack(losses[:-1]).mean(), None, None
        if recompute:
            # Avoid retaining two full MeT graphs for the two supervised passes.
            pred = checkpoint(velocity, history, x_s, time, use_reentrant=False)
        else:
            pred = velocity(history, x_s, time)
        return F.mse_loss(pred.float(), v_target), noise, pred

    def _sample_rollout(self, batch_idx):
        # All ranks share the lead for this microbatch. Keep the per-rank FM RNG independent.
        rng = random.Random(f"{self.base_seed}:{self.current_epoch}:{batch_idx}")
        return rng.choices(self.rollout_steps, weights=self.rollout_probs)[0]

    def _pushforward_loss(self, history, future, batch_idx):
        k = self._sample_rollout(batch_idx)
        if k > 1:
            generated = self.forecast_latents(history, n_frames=k - 1, use_ema=False)
            history = torch.cat((history, generated), dim=1)[:, -self.in_frames:]
            # Autocast may reuse detached no-grad weights in the supervised forward.
            torch.clear_autocast_cache()
        loss, _, _ = self._flow_step(history, future[:, k - 1], self.velocity, train_cfm=True)
        self._log_train_terms({"train_rollout_k": loss.new_tensor(k), "train_fm_loss": loss.detach()},
                              len(history))
        return loss

    def _flow_loss(
        self, batch: tuple[torch.Tensor, torch.Tensor], velocity: nn.Module, *,
        supervise_exits=False, train_aux=False, batch_idx=0,
    ) -> torch.Tensor:
        history, future = batch
        # Warmup runs score the same true-frame transitions with EMA at validation.
        persistent = self.persistent_memory and (train_aux or self.supervised_steps is not None)
        rollout = train_aux and self.rollout_weight > 0
        stochastic = train_aux and self.rollout_steps
        frames = self.rollout_steps[-1] if stochastic else (2 if rollout else self.out_frames)
        if persistent:
            frames = self.supervised_steps or 12
            if self.supervised_steps and history.shape[1] != self.memory_warmup_steps + 1:
                raise ValueError("Expected the warmup frames followed by one supervised input.")
        if future.ndim != 5 or future.shape[1:] != (frames, 4, self.latent_size, self.latent_size):
            raise ValueError(f"Expected normalized target latents [B, {frames}, 4, H, W].")
        if persistent:
            # Draw independent FM times and noise for all supervised adjacent pairs.
            sequence = torch.cat((history, future), dim=1)
            targets = sequence[:, self.memory_warmup_steps + 1:].flatten(0, 1)
            predict = partial(velocity.predict_transitions, warmup_steps=self.memory_warmup_steps)
            loss, _, _ = self._flow_step(sequence[:, :-1], targets, predict)
            return loss
        if stochastic:
            return self._pushforward_loss(history, future, batch_idx)
        target = future if self.out_frames > 1 else future[:, 0]
        loss, noise, pred = self._flow_step(
            history, target, velocity, supervise_exits=supervise_exits, recompute=rollout, train_cfm=train_aux
        )
        if not train_aux or not (self.fourier_ap_weight or rollout):
            return loss

        terms = {"train_fm_loss": loss.detach()}
        if self.fourier_ap_weight:
            ap = fourier_ap_loss(noise.float() + pred.float(), future[:, 0])
            terms["train_ap_loss"] = ap.detach()
            loss = loss + self.fourier_ap_weight * ap
        if rollout:
            # The CFM input above contains the true first frame. Only roll in a
            # fresh, no-grad forecast from history and independent Gaussian noise.
            first = self.forecast_latents(history, n_frames=1, use_ema=False)
            shifted = torch.cat((history[:, 1:], first), dim=1)
            second, _, _ = self._flow_step(shifted, future[:, 1], velocity, recompute=True, train_cfm=True)
            terms["train_rollout_loss"] = second.detach()
            loss = loss + self.rollout_weight * second
        self._log_train_terms(terms, len(history))
        return loss

    def _log_train_terms(self, terms, batch_size):
        self.log_dict(terms, on_step=False, on_epoch=True, sync_dist=True, batch_size=batch_size)

    def training_step(self, batch: tuple[torch.Tensor, torch.Tensor], batch_idx: int) -> torch.Tensor:
        loss = self._flow_loss(batch, self.velocity, supervise_exits=self.deep_supervision,
                               train_aux=True, batch_idx=batch_idx)
        self.log("train_loss", loss, on_step=True, on_epoch=True, sync_dist=True)
        return loss

    def validation_step(self, batch: tuple[torch.Tensor, torch.Tensor], batch_idx: int) -> torch.Tensor:
        loss = self._flow_loss(batch, self.ema if self.ema is not None else self.velocity)
        self.log("val_loss", loss, on_step=False, on_epoch=True, sync_dist=True)
        return loss

    def on_load_checkpoint(self, checkpoint):
        saved = (checkpoint.get("hyper_parameters") or {}).get("model_args", {})
        for key in ("window_size", "shift_size", "c2ot_weight", "motion_aware_gru", "persistent_memory"):
            if saved.get(key, 0) != self.hparams.model_args.get(key, 0):
                raise ValueError(f"Resume requires the same {key} as the training checkpoint.")
        if self.rollout_steps:
            if rollout_schedule(saved) != (self.rollout_steps, self.rollout_probs):
                raise ValueError("Resume requires the same rollout experiment. Initialize from a baseline with warm_start_checkpoint.")

    def load_baseline_ema(self, path, output_dir):
        """Initialize both networks from a single-step MeT checkpoint, leaving optimizer and epoch fresh."""
        if not path or Path(path).resolve().parent == (Path(output_dir) / "checkpoints").resolve():
            raise ValueError("Provide warm_start_checkpoint from a separate baseline run.")
        source = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        args = source["hyper_parameters"]["model_args"]
        if self.in_frames == 6 and any(args.get(k) != self.hparams.model_args.get(k)
                                       for k in ("window_size", "shift_size")):
            raise ValueError("Six-frame warm start requires the same Swin windows and shifts")
        if (args.get("backbone", "met") != "met" or args.get("rollout_mode") or args.get("rollout_weight")
                or args.get("fourier_ap_weight") or args.get("num_heads", 6) != self.velocity.blocks[0].num_heads):
            raise ValueError("Expected a matching single-step MeT baseline checkpoint.")
        ema = {key[4:]: value for key, value in source["state_dict"].items() if key.startswith("ema.")}
        if self.ema is None or not ema or not all(torch.isfinite(v).all() for v in ema.values()):
            raise ValueError("Warm start requires a finite baseline EMA and use_ema=True.")
        self.velocity.load_state_dict(ema, strict=True)
        self.ema.load_state_dict(ema, strict=True)
        print(f"MeT warm start from baseline EMA: {path}", flush=True)

    def configure_optimizers(self) -> torch.optim.Optimizer:
        return torch.optim.AdamW(
            self.velocity.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay
        )

    def optimizer_step(self, epoch, batch_idx, optimizer, optimizer_closure=None):
        super().optimizer_step(epoch, batch_idx, optimizer, optimizer_closure)
        if self.ema is not None:
            with torch.no_grad():
                for avg, current in zip(self.ema.parameters(), self.velocity.parameters()):
                    avg.lerp_(current, 1.0 - self.ema_decay)

    @staticmethod
    def _euler(net, prefix, x, steps):
        dt = 1.0 / steps
        for step in range(steps):
            flow_time = torch.full((x.shape[0],), step * dt, device=x.device, dtype=torch.float32)
            x = x + dt * net.predict_velocity(x, flow_time, prefix)
        return x

    @torch.no_grad()
    def forecast_latents(
        self,
        history: torch.Tensor,
        n_frames: int,
        steps: int | None = None,
        generator: torch.Generator | None = None,
        use_ema: bool | None = None,
    ) -> torch.Tensor:
        """Keep the prefix fixed during integration. Commit only completed forecasts."""
        steps = self.sample_steps if steps is None else steps
        if n_frames < 1 or steps < 1:
            raise ValueError("n_frames and steps must be positive.")
        use_ema = self.use_ema if use_ema is None else use_ema
        if use_ema and self.ema is None:
            raise ValueError("EMA forecasting requires a model configured with use_ema=True.")
        net = self.ema if use_ema else self.velocity

        predictions = []
        prefix = net.encode_history(history)
        for start in range(0, n_frames, self.out_frames):
            # Draw in lead order so paired single-frame and joint runs see the same noise.
            noise = [
                torch.randn(history[:, -1].shape, device=history.device, dtype=history.dtype, generator=generator)
                for _ in range(self.out_frames)
            ]
            x = noise[0] if self.out_frames == 1 else torch.stack(noise, dim=1)
            x = self._euler(net, prefix, x, steps)
            block = x[:, None] if self.out_frames == 1 else x
            predictions.append(block)
            if start + self.out_frames < n_frames:
                if self.persistent_memory:
                    prefix = net.advance_memory(x, prefix)
                else:
                    history = torch.cat((history, block), dim=1)[:, -self.in_frames:]
                    prefix = net.encode_history(history)

        return torch.cat(predictions, dim=1)[:, :n_frames]
