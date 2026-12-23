"""H20 SEVIR training. The upstream model, optimizer, EMA and eval.py are reused."""
import argparse
import json
import math
import os
import shutil
import subprocess
import time
from datetime import datetime, timedelta
from pathlib import Path

import lightning.pytorch as pl
import torch
from lightning.pytorch.callbacks import Checkpoint, EarlyStopping
from lightning.pytorch.loggers import CSVLogger
from lightning.pytorch.strategies import DDPStrategy
from torch.utils.data import BatchSampler, DataLoader, DistributedSampler, Subset

from met_lfm.config import load_config, rollout_schedule
from met_lfm.data import build_dataset, build_train_dataset
from met_lfm.model import MeTLFM

WORLDS = (2, 4, 6, 8)
N_TRAIN, N_VAL, PARAMS = 51447, 13710, 133974288
PARAMS_BY_HISTORY = {13: PARAMS, 6: PARAMS - 7 * 768}  # one frame embedding per input
N_TRAIN_W3S6, N_VAL_W3S6 = 48929, 13165
PARAMS_W3S6_D512 = 71_854_596
N_TRAIN_12 = 46411
N_VAL_12 = 12620
BATCH, EFFECTIVE = 26, 408


def shard_count(world, batch_size=BATCH):
    if batch_size in (2, 4, 6) and world == 2:
        return EFFECTIVE // batch_size
    if batch_size == 34 and world == 2:
        return 12
    if batch_size != BATCH:
        raise ValueError("Microbatches of 2, 4, 6 or 34 windows require two GPUs")
    return 18 if world == 6 else 16


def process_vram_mib(pid, uuid):
    """NVML accounting via nvidia-smi without importing additional packages into the venv."""
    try:
        report = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory", "--format=csv,noheader,nounits"],
            timeout=8, text=True)
        for line in report.splitlines():
            gpu, proc, memory = (s.strip() for s in line.split(","))
            if proc == str(pid) and gpu.lower() == "gpu-" + uuid.lower():
                return int(memory)
    except (OSError, subprocess.SubprocessError, ValueError):
        pass
    return None


def accumulation(world, batch_size=BATCH):
    if world not in WORLDS or shard_count(world, batch_size) % world:
        raise ValueError(f"Unsupported world size {world}")
    return shard_count(world, batch_size) // world


class WindowBatches(BatchSampler):
    """Shuffle once per epoch. Assign each of the logical microbatches to exactly one rank."""
    def __init__(self, dataset, rank, world, seed, shuffle, batch_size=BATCH):
        accumulation(world, batch_size)
        if not 0 <= rank < world:
            raise ValueError("Rank is outside the process group")
        # Lightning calls sampler.set_epoch on the wrapped sampler.
        order = DistributedSampler(dataset, num_replicas=1, rank=0, seed=seed, shuffle=shuffle)
        super().__init__(order, batch_size, False)
        self.rank, self.world = rank, world
        self.shards = shard_count(world, batch_size)
        self.count = len(dataset)
        self.groups = math.ceil(self.count / EFFECTIVE)
        if self.count == 0 or 0 < self.count % EFFECTIVE < self.shards:
            raise ValueError("Tail must contain at least one sample per microbatch")

    def __len__(self):
        return self.groups * (self.shards // self.world)

    def __iter__(self):
        indices = list(self.sampler)
        for start in range(0, len(indices), EFFECTIVE):
            actual = min(EFFECTIVE, len(indices) - start)
            size, extra = divmod(actual, self.shards)
            for shard in range(self.rank, self.shards, self.world):
                left = start + shard * size + min(shard, extra)
                yield indices[left:left + size + (shard < extra)]


class PlanMeT(MeTLFM):
    n_val_rollout = 0

    def _batch_seed(self, batch_idx, validation):
        # Seed by logical shard, not by host. Six GPUs use a different shard layout.
        epoch = 0 if validation else self.current_epoch + 1
        seed = self.base_seed + epoch * 1000000 + batch_idx * self.trainer.world_size + self.global_rank
        if self.device.type == "cuda":
            torch.cuda.manual_seed(seed)
        else:
            torch.default_generator.manual_seed(seed)

    def on_train_epoch_start(self):
        self.tr_stats = torch.zeros(2, dtype=torch.float64, device=self.device)

    def on_validation_epoch_start(self):
        self.va_stats = torch.zeros(2, dtype=torch.float64, device=self.device)
        if self.n_val_rollout:
            self.roll_stats = torch.zeros(13, dtype=torch.float64, device=self.device)

    def _log_stats(self, name, stats, expected):
        # Reduce weighted sums and counts separately. An integer rank-mean of
        # the local counts would truncate when the last shards are unequal.
        total, count = self.trainer.strategy.reduce(stats, reduce_op="sum")
        if int(count) != expected:
            raise RuntimeError(f"{name}: expected {expected} windows, got {int(count)}")
        self.log(name, (total / count).float(), on_step=False, on_epoch=True, sync_dist=True, batch_size=1)

    def _log_train_terms(self, terms, batch_size):
        # Unequal shards: sum each batch's contribution to the global sample mean.
        weighted = {name: value.double() * (batch_size / self.n_train) for name, value in terms.items()}
        self.log_dict(weighted, on_step=False, on_epoch=True, reduce_fx="sum", sync_dist=True)

    def on_train_epoch_end(self):
        self._log_stats("train_loss", self.tr_stats, self.n_train)

    def on_validation_epoch_end(self):
        self._log_stats("val_loss", self.va_stats, self.n_val)
        if self.n_val_rollout:
            totals = self.trainer.strategy.reduce(self.roll_stats, reduce_op="sum")
            if int(totals[-1]) != self.n_val_rollout:
                raise RuntimeError("Incomplete 12-step validation")
            leads = totals[:-1] / totals[-1]
            if not torch.isfinite(leads).all():
                raise ValueError("Non-finite validation velocity loss")
            self.rollout_scores = leads.tolist()
            scores = {f"val_vpred_step_{k:02d}": v.float() for k, v in enumerate(leads, 1)}
            scores["val_rollout_mse"] = leads.mean().float()
            self.log_dict(scores, on_step=False, on_epoch=True, batch_size=1, sync_dist=True)

    def training_step(self, batch, batch_idx):
        self._batch_seed(batch_idx, False)
        loss = self._flow_loss(batch, self.velocity, train_aux=True, batch_idx=batch_idx)
        n = len(batch[0])
        self.tr_stats[0].add_(loss.detach().double(), alpha=n)
        self.tr_stats[1].add_(n)
        # Lightning divides by accumulation and DDP averages across ranks. Correct
        # for unequal batches, including the final partial group.
        update = batch_idx // self.trainer.accumulate_grad_batches
        actual = min(EFFECTIVE, self.n_train - update * EFFECTIVE)
        return loss * (n * self.trainer.accumulate_grad_batches * self.trainer.world_size / actual)

    @torch.no_grad()
    def rollout_vpred(self, history, future):
        """Score each true target, rolling history forward only with independent EMA samples."""
        losses = []
        prefix = self.ema.encode_history(history)
        for k in range(12):
            # Score the true target without writing it into the forecast state.
            def velocity(_, x, t):
                return self.ema.predict_velocity(x, t, prefix)
            loss, _, _ = self._flow_step(history, future[:, k], velocity)
            losses.append(loss)
            if k < 11:
                generated = self._euler(self.ema, prefix, torch.randn_like(history[:, -1]), self.sample_steps)
                if self.persistent_memory:
                    prefix = self.ema.advance_memory(generated, prefix)
                else:
                    history = torch.cat((history[:, 1:], generated[:, None]), dim=1)
                    prefix = self.ema.encode_history(history)
        return torch.stack(losses)

    def validation_step(self, batch, batch_idx, dataloader_idx=0):
        self._batch_seed(batch_idx, True)
        if dataloader_idx == 1:
            losses = self.rollout_vpred(*batch)
            self.roll_stats[:-1].add_(losses.double(), alpha=len(batch[0]))
            self.roll_stats[-1].add_(len(batch[0]))
            return
        loss = self._flow_loss(batch, self.ema)
        self.va_stats[0].add_(loss.detach().double(), alpha=len(batch[0]))
        self.va_stats[1].add_(len(batch[0]))


def targets(epoch, improved, stopping, cfg):
    names = []
    if improved:
        names.append("best.ckpt")
    if stopping or epoch % cfg["checkpoint_interval"] == 0:
        names.append("last.ckpt")
    if epoch in cfg["milestones"]:
        names.append(f"epoch_{epoch:03d}.ckpt")
    return names


def check_state(path, signature, epoch=None, scan=False, *, extend=False):
    # Full optimizer deserialization requires a trusted, locally owned run directory.
    ck = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    meta = ck["h20"]
    if extend:
        # The source has a 50-epoch schedule and was initialized from a single-step EMA.
        saved = meta["signature"]
        signature = dict(signature, max_epochs=50, patience=50, milestones=list(range(5, 51, 5)),
                         warm_start_checkpoint=saved["warm_start_checkpoint"])
        del signature["resume_from_checkpoint"]
        # Only the legacy 13-frame run was transferred between servers.
        if signature["data"]["in_frames"] == 13:
            signature["model"] = dict(signature["model"], vae_checkpoint_path=saved["model"]["vae_checkpoint_path"])
            signature["data"] = dict(signature["data"])
            for key in ("zarr_root", "event_timestamps_path", "vil_missing_path", "latent_stats_path"):
                signature["data"][key] = saved["data"][key]
        model = signature["model"]
        groups = ck["optimizer_states"][0]["param_groups"]
        if (meta["reason"] != "max_epochs" or meta["step"] != 5700 or not groups
                or len(ck["optimizer_states"]) != 1 or ck.get("lr_schedulers")
                or any(g["lr"] != model["learning_rate"] or g["weight_decay"] != model["weight_decay"]
                       for g in groups)):
            raise RuntimeError("Expected a completed MeT rollout at step 5700 with the original AdamW settings")
    if meta["signature"] != signature or (epoch is not None and meta["epoch"] != epoch):
        raise RuntimeError(f"Checkpoint signature/epoch mismatch: {path}")
    step = meta["epoch"] * math.ceil(signature["train"] / EFFECTIVE)
    if ck["global_step"] != step or ck["epoch"] + 1 != meta["epoch"] or not ck.get("loops"):
        raise RuntimeError(f"Unexpected progress in {path}")
    early = next(v for k, v in ck["callbacks"].items() if k.startswith("EarlyStopping"))
    if (int(early["wait_count"]) != meta["wait_count"] or float(early["best_score"]) != meta["best_val"]
            or int(early["patience"]) != signature["patience"]):
        raise RuntimeError("Early stopping counters disagree")
    sd = ck["state_dict"]
    main = {k[9:]: v for k, v in sd.items() if k.startswith("velocity.")}
    ema = {k[4:]: v for k, v in sd.items() if k.startswith("ema.")}
    adam = ck["optimizer_states"][0]
    if signature.get("model", {}).get("window_size"):
        groups = adam["param_groups"]
        if (len(ck["optimizer_states"]) != 1 or ck.get("lr_schedulers") or not groups
                or any(g["lr"] != signature["model"]["learning_rate"]
                       or g["weight_decay"] != signature["model"]["weight_decay"] for g in groups)):
            raise RuntimeError(f"Swin optimizer settings disagree with the checkpoint signature: {path}")
    opt = adam["state"]
    if (sum(v.numel() for v in main.values()) != signature["params"] or main.keys() != ema.keys()
            or any(main[k].shape != ema[k].shape for k in main) or len(opt) != len(main)
            or any(int(s["step"]) != step for s in opt.values())):
        raise RuntimeError("Incomplete weights, EMA or AdamW state")
    if scan:
        for x in list(sd.values()) + [s[k] for s in opt.values() for k in ("exp_avg", "exp_avg_sq")]:
            if not torch.isfinite(x).all():
                raise ValueError(f"Non-finite checkpoint tensor: {path}")
    return meta


def publish(path, destinations, signature, epoch):
    """Publish only after readback. Keep any old destination until atomic replace."""
    check_state(path, signature, epoch, scan=True)
    with path.open("r+b") as f:
        os.fsync(f.fileno())
    # Each name is an independent file. Update last only after the other saves succeed.
    for name in sorted(destinations, key=lambda x: x == "last.ckpt"):
        dst = path.parent / name
        if name.startswith("epoch_") and dst.exists():
            check_state(dst, signature, epoch, scan=True)
            continue
        if name == "last.ckpt" or len(destinations) == 1:
            os.replace(path, dst)
        else:
            tmp = path.with_name(path.name + ".copy")
            shutil.copyfile(path, tmp)
            with tmp.open("r+b") as f:
                os.fsync(f.fileno())
            check_state(tmp, signature, epoch, scan=True)
            os.replace(tmp, dst)
    if os.name == "posix":
        fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    path.unlink(missing_ok=True)


def latest(out, signature, *, scan_source=False):
    root = out / "checkpoints"
    options = []
    for name in ["last.ckpt", "best.ckpt"] + [f"epoch_{e:03d}.ckpt" for e in signature["milestones"]]:
        path = root / name
        if path.exists():
            meta = check_state(path, signature)
            options.append((meta["epoch"], path, meta))
    if not options and signature.get("swin_resume_checkpoint"):
        path = Path(signature["swin_resume_checkpoint"])
        if path.name != "best.ckpt":
            raise ValueError("The initial Swin continuation must use the original best.ckpt")
        if path.parent.resolve() == root.resolve():
            raise ValueError("Use a separate output directory for the Swin continuation")
        if (out / "events.jsonl").exists():
            with (out / "events.jsonl").open() as log:
                if any(json.loads(row).get("saved") for row in log if row.strip()):
                    raise RuntimeError("Missing Swin continuation checkpoints")
        # Only the original Swin plan may cross this boundary. Local resumes stay strict.
        original = dict(signature, model=dict(signature["model"], weight_decay=1e-4))
        del original["swin_resume_checkpoint"]
        del original["model"]["drop_path_rate"]
        meta = check_state(path, original)
        if meta["epoch"] >= signature["max_epochs"]:
            raise RuntimeError("No remaining Swin training epochs")
        return path, dict(meta, reason="swin_resume")
    if not options and signature.get("resume_from_checkpoint"):
        # The source is read-only. Never fall back to warm start or redo a saved continuation.
        events = out / "events.jsonl"
        if events.exists():
            with events.open() as f:
                if any(r.get("saved") for r in map(json.loads, f) if r["event"] == "epoch"):
                    raise RuntimeError("Missing continuation checkpoints")
        path = Path(signature["resume_from_checkpoint"])
        meta = check_state(path, signature, epoch=50, scan=scan_source, extend=True)
        return path, dict(meta, reason="extend_50_to_100")
    if not options:
        return None, None
    _, path, meta = max(options, key=lambda item: item[0])
    return path, meta


def record(out, data):
    row = json.dumps(dict(time=datetime.now().astimezone().isoformat(timespec="seconds"), **data),
                     allow_nan=False)
    print("H20", row, flush=True)
    with (out / "events.jsonl").open("a") as f:
        f.write(row + "\n")


class Storage(Checkpoint):
    """Runs after Lightning EarlyStopping at the end of the complete validation pass."""
    def __init__(self, out, cfg, signature, early, pause_epoch=None, probe=False):
        self.probe = probe
        self.out, self.cfg, self.signature, self.early = out, cfg, signature, early
        self.pause_epoch = pause_epoch
        self.meta = None

    def on_save_checkpoint(self, trainer, pl_module, checkpoint):
        checkpoint["h20"] = self.meta

    def on_train_start(self, trainer, pl_module):
        if self.cfg.get("swin_resume_checkpoint"):
            # Lightning has restored the old AdamW parameter groups, including their decay.
            opt = trainer.optimizers[0]
            step = trainer.global_step
            if (step < 1 or step != trainer.current_epoch * math.ceil(pl_module.n_train / EFFECTIVE)
                    or not opt.state or any(int(s["step"]) != step for s in opt.state.values())
                    or any(g["lr"] != pl_module.learning_rate for g in opt.param_groups)):
                raise RuntimeError("Swin progress or AdamW state was not restored")
            for group in opt.param_groups:
                group["weight_decay"] = pl_module.weight_decay
            drop = pl_module.velocity.blocks[-1].drop_path
            if drop != 0.2 or any(g["weight_decay"] != 0.01 for g in opt.param_groups):
                raise RuntimeError("Incorrect Swin regularization after restore")
            # A completed early stop would otherwise terminate again after one epoch.
            previous_wait = self.early.wait_count
            if previous_wait >= self.early.patience:
                self.early.wait_count = 0
            if trainer.is_global_zero:
                record(self.out, dict(event="swin_resume", global_step=step, previous_wait=previous_wait,
                                      wait_count=self.early.wait_count, best_val=float(self.early.best_score),
                                      lr=opt.param_groups[0]["lr"], weight_decay=opt.param_groups[0]["weight_decay"],
                                      drop_path_rate=drop))
        if self.cfg.get("resume_from_checkpoint"):
            # Lightning also restores the old patience. Keep wait_count and best_score.
            self.early.patience = self.cfg["patience"]
            opt = trainer.optimizers[0]
            steps = math.ceil(self.signature["train"] / EFFECTIVE)
            if (trainer.current_epoch < 50 or trainer.global_step != trainer.current_epoch * steps
                    or not opt.state or any(int(s["step"]) != trainer.global_step for s in opt.state.values())
                    or any(g["lr"] != pl_module.learning_rate or g["weight_decay"] != pl_module.weight_decay
                           for g in opt.param_groups)):
                raise RuntimeError("Rollout training progress or AdamW was not fully restored")
        if trainer.is_global_zero:
            record(self.out, dict(event="start", next_epoch=trainer.current_epoch + 1,
                global_step=trainer.global_step, wait_count=self.early.wait_count,
                world=trainer.world_size, accumulation=trainer.accumulate_grad_batches,
                params=self.signature["params"]))

    def on_train_epoch_start(self, trainer, pl_module):
        if pl_module.device.type == "cuda":
            torch.cuda.synchronize()
        self.t0 = time.monotonic()
        if pl_module.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if (batch_idx + 1) % trainer.accumulate_grad_batches != 0:
            return
        update = (batch_idx + 1) // trainer.accumulate_grad_batches
        if update not in (1, 2, 3) and update % 10 and batch_idx + 1 != trainer.num_training_batches:
            return
        if pl_module.device.type == "cuda":
            torch.cuda.synchronize()
        if trainer.is_global_zero:
            record(self.out, dict(event="progress", epoch=trainer.current_epoch + 1, update=update,
                global_step=trainer.global_step, elapsed=round(time.monotonic()-self.t0, 3),
                peak_alloc_GiB=round(torch.cuda.max_memory_allocated()/2**30, 3)
                if pl_module.device.type == "cuda" else None))

    def on_validation_start(self, trainer, pl_module):
        self.val_start = time.monotonic()
        if trainer.is_global_zero:
            record(self.out,dict(event="validation_start",epoch=trainer.current_epoch+1,train_s=self.val_start-self.t0))

    def on_validation_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0):
        if trainer.is_global_zero and (batch_idx+1) % 25 == 0:
            record(self.out,dict(event="validating_rollout" if dataloader_idx else "validating",
                                 batch=batch_idx+1,elapsed=round(time.monotonic()-self.val_start,2)))

    def on_train_epoch_end(self, trainer, pl_module):
        epoch = trainer.current_epoch + 1
        metrics = trainer.callback_metrics
        val, train = float(metrics["val_loss"]), float(metrics["train_loss"])
        if not all(math.isfinite(x) for x in (val, train)):
            raise ValueError("Non-finite loss, retaining the previous checkpoint")
        expected = epoch * math.ceil(self.signature["train"] / EFFECTIVE)
        if trainer.global_step != expected:
            raise RuntimeError(f"Unexpected step {trainer.global_step}, expected {expected}")
        pause = trainer.strategy.broadcast((self.out / "PAUSE").exists() or epoch == self.pause_epoch)
        reason = ("early_stop" if self.early.wait_count >= self.early.patience else
                  "max_epochs" if epoch >= trainer.max_epochs else "pause" if pause else None)
        if reason:
            trainer.should_stop = True
        end = time.monotonic()
        self.meta = dict(epoch=epoch, step=trainer.global_step, world=trainer.world_size,
                         best_val=float(self.early.best_score), wait_count=self.early.wait_count,
                         reason=reason, signature=self.signature)
        names = targets(epoch, self.early.wait_count == 0, bool(reason), self.cfg)
        if self.probe:
            names = []
        if names:
            if trainer.is_global_zero:
                # A copy is published before replacing the rolling state.
                size = self.signature["params"] * 16
                required = size * (len(names) + 1) + 512 * 2**20
                if shutil.disk_usage(self.out).free < required:
                    raise OSError("Insufficient free space to safely replace checkpoints")
            tmp = self.out / "checkpoints" / f".pending-{epoch:03d}.ckpt"
            trainer.save_checkpoint(tmp, weights_only=False)
            if trainer.is_global_zero:
                publish(tmp, names, self.signature, epoch)
            trainer.strategy.barrier()
        if pl_module.device.type == "cuda":
            vram = torch.cuda.get_device_properties(pl_module.device).total_memory
            peak = torch.cuda.max_memory_allocated(pl_module.device)
            reserved = torch.cuda.max_memory_reserved(pl_module.device)
            gpu = str(torch.cuda.get_device_properties(pl_module.device).uuid).lower().removeprefix("gpu-")
            own = process_vram_mib(os.getpid(), gpu)
            frac = (own*2**20 if own is not None else reserved) / vram
            print(f"H20_MEMORY rank={trainer.global_rank} peak_GiB={peak/2**30:.3f} "
                  f"reserved_GiB={reserved/2**30:.3f} process_MiB={own} "
                  f"pct={100*frac:.2f} basis={'NVML' if own is not None else 'reserved_peak'}",
                  flush=True)
            if self.probe and not pl_module.persistent_memory and trainer.world_size in (2, 4) and frac <= 0.80:
                raise RuntimeError("Check GPU memory target before full training")
        if trainer.is_global_zero:
            wall = time.monotonic() - self.t0
            record(self.out, dict(event="epoch", epoch=epoch, global_step=trainer.global_step,
                   train_loss=train, val_loss=val, best_val=self.meta["best_val"],
                   **(dict(monitor="val_rollout_mse", val_rollout_mse=float(metrics["val_rollout_mse"]),
                           val_vpred_by_step=pl_module.rollout_scores) if pl_module.n_val_rollout else {}),
                   wait_count=self.early.wait_count, world=trainer.world_size,
                   train_s=round(self.val_start-self.t0, 3), val_s=round(end-self.val_start, 3),
                   wall_s=round(wall, 3), gpu_hours=round(wall*trainer.world_size/3600, 6)
                   if pl_module.device.type == "cuda" else 0, saved=names, reason=reason))
            if pause:
                (self.out / "PAUSE").unlink(missing_ok=True)


def signature_for(cfg, params, ntrain, nval):
    t = cfg["train_args"]
    return dict(schema=1, params=params, train=ntrain, val=nval,
                model=cfg["model_args"], data=cfg["data_args"],
                **({"monitor_metric": t["monitor_metric"], "val_rollout": N_VAL_12}
                   if t.get("monitor_metric") == "val_rollout_mse" else {}),
                **({"swin_resume_checkpoint": t["swin_resume_checkpoint"]} if t.get("swin_resume_checkpoint") else {}),
                **({"warm_start_checkpoint": t["warm_start_checkpoint"]} if t.get("warm_start_checkpoint") else {}),
                **({"resume_from_checkpoint": t["resume_from_checkpoint"]} if t.get("resume_from_checkpoint") else {}),
                **{k:t[k] for k in ("seed", "batch_size", "effective_batch", "precision", "gradient_clip_val",
                                    "max_epochs", "patience", "milestones", "checkpoint_interval")})


def production_config(path):
    cfg = load_config(path)
    t = cfg["train_args"]
    required = dict(max_epochs=300, patience=32, milestones=[100, 200, 300], batch_size=BATCH,
                    effective_batch=EFFECTIVE, checkpoint_interval=2, precision="bf16-mixed", accelerator="gpu")
    model = cfg["model_args"]
    steps, _ = rollout_schedule(model)
    data = cfg["data_args"]
    history = data["in_frames"]
    if history not in PARAMS_BY_HISTORY or data.get("window_start_offset", 0) != 13 - history:
        raise ValueError("Expected forecast origins aligned with the 13-frame baseline")
    if model["dim"] == 512:
        # Only the four-GRU PS1 plan has been sized for D512.
        architecture = dict(persistent_memory=True, patch_size=1, latent_size=48, num_heads=16,
                            window_size=8, shift_size=4, memory_layers=[3, 6, 9, 12], memory_dim=768)
        if any(model.get(k) != v for k, v in architecture.items()):
            raise ValueError("Expected D512-H768 PS1 with GRUs at blocks 3, 6, 9, 12")
        required.update(val_batch_size=6, cuda_memory_fraction=0.95)
    if model.get("persistent_memory"):
        if (history != 6 or data["out_frames"] != 1 or steps or t.get("swin_resume_checkpoint")
                or t.get("warm_start_checkpoint") or t.get("resume_from_checkpoint")):
            raise ValueError("Persistent MeT requires a fresh IN6 single-frame model")
        plan = (model["patch_size"], data.get("memory_warmup_steps"), data.get("supervised_steps"))
        if plan not in ((2, None, None), (1, 3, 6)):
            raise ValueError("Expected Persistent PS2 or PS1 with three warmup and six supervised steps")
        if model["patch_size"] == 1:
            required.update(devices=2, batch_size=6 if model["dim"] == 512 else 2, monitor_metric="val_loss")
        else:
            required.update(devices=2, batch_size=4, monitor_metric="val_rollout_mse")
    elif history == 6 and steps:
        if (model.get("window_size") != 8 or model.get("shift_size") != 4
                or t.get("swin_resume_checkpoint") or t.get("monitor_metric") != "val_rollout_mse"):
            raise ValueError("Six-frame rollout requires fixed windows and 12-step validation")
        if t.get("resume_from_checkpoint"):
            source = Path(t["resume_from_checkpoint"])
            if (source.name != "epoch_050.ckpt" or source.parent == Path(t["output_dir"]) / "checkpoints"
                    or model.get("drop_path_rate") != 0.2):
                raise ValueError("Resume the six-frame rollout from epoch_050.ckpt into a separate run")
            required.update(devices=2, batch_size=34)
        else:
            if Path(t.get("warm_start_checkpoint", "")).name != "best.ckpt" or t["batch_size"] not in (26, 34):
                raise ValueError("Six-frame rollout requires best.ckpt and batch size 26 or 34")
            required.update(devices=2, batch_size=t["batch_size"])
    elif t.get("monitor_metric", "val_loss") != "val_loss":
        raise ValueError("Rollout MSE selection requires six-frame fine-tuning")
    elif history == 6 and (t.get("swin_resume_checkpoint") or t.get("warm_start_checkpoint")
                           or t.get("resume_from_checkpoint") or data["out_frames"] != 1):
        raise ValueError("The six-frame experiment starts from scratch or its own checkpoints")
    if t.get("swin_resume_checkpoint"):
        if not Path(t["swin_resume_checkpoint"]).is_absolute():
            raise ValueError("swin_resume_checkpoint requires an absolute path")
        if (steps or t.get("resume_from_checkpoint") or t.get("warm_start_checkpoint")
                or model.get("window_size") != 8 or model.get("shift_size") != 4
                or model.get("weight_decay") != 0.01 or model.get("drop_path_rate") != 0.2
                or model["learning_rate"] != 1e-4):
            raise ValueError("Unexpected Swin continuation plan")
    if t.get("resume_from_checkpoint"):
        required.update(max_epochs=100, patience=100, milestones=list(range(55, 101, 5)), devices=2)
        expected_adamw = (5e-5, 0.01) if history == 6 else (1e-5, 1e-4)
        if (not steps or steps[-1] != 12 or t.get("warm_start_checkpoint")
                or (model["learning_rate"], model["weight_decay"]) != expected_adamw
                or cfg["data_args"]["out_frames"] != 1):
            raise ValueError("Expected a rollout continuation without a baseline warm start")
    elif steps:
        required.update(max_epochs=50, patience=50, milestones=list(range(5, 51, 5)))
        if steps[-1] != 12 or not t.get("warm_start_checkpoint") or cfg["data_args"]["out_frames"] != 1:
            raise ValueError("Expected a 12-lead MeT fine-tuning plan with a baseline checkpoint.")
    if (model["dim"] not in (512, 768) or model["depth"] != 18 or not model["use_ema"]
            or not all(t.get(k) == v for k, v in required.items())):
        raise ValueError("Unexpected production training plan")
    return cfg


def datasets(cfg):
    train = build_train_dataset(cfg)
    val = build_dataset(cfg["data_args"], "val", latents=True)
    if "supervised_steps" in cfg["data_args"]:
        expected = N_TRAIN_W3S6, N_VAL_W3S6
    else:
        expected = (N_TRAIN_12 if train.out_frames == 12 else N_TRAIN), N_VAL
    if (len(train), len(val)) != expected:
        raise ValueError("SEVIR split sizes changed")
    return train, val


def rollout_dataset(cfg):
    ds = build_dataset(cfg["data_args"], "val", latents=True, forecast_frames=12)
    if len(ds) != N_VAL_12:
        raise ValueError("SEVIR 12-step validation split changed")
    return ds


def expected_params(cfg):
    if cfg["model_args"]["dim"] == 512:
        return PARAMS_W3S6_D512
    count = PARAMS_BY_HISTORY[cfg["data_args"]["in_frames"]]
    if cfg["model_args"].get("persistent_memory"):
        count -= (cfg["data_args"]["in_frames"] - 1) * 768
        if cfg["model_args"]["patch_size"] == 1:
            # More spatial positions, smaller patch projection and velocity head.
            count += (48**2 - 24**2) * 768 - (16 - 4) * (2 * 768 + 1)
    if cfg["model_args"].get("motion_aware_gru"):
        # Two independent offset heads (1x1, 3x3) and spatial gates (1x1).
        count += 2 * ((768 + 512 + 1) * 64 + (64 * 3 * 3 + 1) * 2 + (768 + 2 * 512 + 1))
    return count


def preflight(cfg):
    train, val = datasets(cfg)
    rollout = cfg["train_args"].get("monitor_metric") == "val_rollout_mse"
    with torch.device("meta"):
        model = PlanMeT(cfg["model_args"], cfg["data_args"])
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if params != expected_params(cfg):
        raise ValueError(f"Parameter count {params}")
    # The transferred run uses only precomputed latents. The AE is needed for pixel evaluation.
    if (not cfg["train_args"].get("resume_from_checkpoint")
            and not Path(cfg["model_args"]["vae_checkpoint_path"]).is_file()):
        raise FileNotFoundError("Missing FlowCast AE")
    train_frames = (model.supervised_steps or 12) if model.persistent_memory else (
        model.rollout_steps[-1] if model.rollout_steps else (2 if model.rollout_weight else 1))
    history = model.memory_warmup_steps + 1 if model.supervised_steps else model.in_frames
    val_shape = (history, train_frames) if model.supervised_steps else (model.in_frames, 1)
    checks = [(train, history, train_frames), (val, *val_shape)]
    if rollout:
        checks.append((rollout_dataset(cfg), model.in_frames, 12))
    for ds, inputs, frames in checks:
        for i in (0, len(ds)//2, len(ds)-1):
            x, y = (torch.from_numpy(a) for a in ds[i])
            assert x.shape == (inputs,4,48,48) and y.shape == (frames,4,48,48)
            assert torch.isfinite(x).all() and torch.isfinite(y).all()
    out = Path(cfg["train_args"]["output_dir"])
    out.parent.mkdir(parents=True, exist_ok=True)
    sig = signature_for(cfg, params, len(train), len(val))
    resume, meta = latest(out, sig, scan_source=True)
    if resume is None and model.rollout_steps and not Path(cfg["train_args"]["warm_start_checkpoint"]).is_file():
        raise FileNotFoundError(cfg["train_args"]["warm_start_checkpoint"])
    print(json.dumps(dict(params=params, train=len(train), val=len(val), in_frames=model.in_frames,
                     accumulations={w:accumulation(w, cfg["train_args"]["batch_size"])
                                    for w in ((2,) if rollout or model.persistent_memory else WORLDS)},
                     **({"val_rollout": N_VAL_12, "monitor": "val_rollout_mse"} if rollout else {}),
                     steps_per_epoch=math.ceil(len(train)/EFFECTIVE),
                     tail=len(train)%EFFECTIVE, next_epoch=(meta["epoch"]+1 if meta else 1),
                     resume=str(resume) if resume else None, output=str(out),
                     free_GiB=round(shutil.disk_usage(out.parent).free/2**30, 2))))
    if meta and meta["reason"] in ("max_epochs", "early_stop"):
        raise RuntimeError("This run has already reached a stopping condition")


def run(cfg, world, rank, mode, out, pause_epoch=None):
    cpu = mode == "cpu"
    t = cfg["train_args"]
    pl.seed_everything(t["seed"], workers=True)
    if cpu:
        if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or torch.cuda.is_available():
            raise RuntimeError("CPU tests require hidden GPUs")
        # Keep the original token grid for window tests. The global CPU smoke uses only 3x3.
        model_args = cfg["model_args"]
        window = model_args.get("window_size")
        model_args.update(dim=16, num_heads=2, memory_dim=8)
        if model_args.get("motion_aware_gru"):
            model_args.update(depth=6, memory_layers=[2, 4])
        elif isinstance(window, list):
            # Keep one W-MSA / SW-MSA pair per stage for progressive CPU tests.
            model_args.update(depth=2 * len(window), memory_layers=list(range(2, 2 * len(window), 2)))
        else:
            model_args.update(depth=2, memory_layers=[1], patch_size=model_args["patch_size"] if window else 16)
        t.update(precision="32-true", num_workers=0, accelerator="cpu", milestones=[2,4,6], val_batch_size=BATCH)
    else:
        if torch.cuda.device_count() != world:
            raise RuntimeError("Visible devices and world size do not match")
        torch.cuda.set_device(rank)
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("BF16 not available")
        torch.cuda.set_per_process_memory_fraction(t.get("cuda_memory_fraction", 0.84), rank)
        if mode == "probe":
            t.update(max_epochs=1, milestones=[])
    train, val = datasets(cfg)
    if cpu:
        # Leave one window per shard in the final partial batch for persistent runs.
        count = EFFECTIVE + shard_count(world, t["batch_size"]) if model_args.get("persistent_memory") else 447
        train, val = Subset(train, range(count)), Subset(val, range(42))
    if mode == "probe":
        train, val = Subset(train, range(3*EFFECTIVE)), Subset(val, range(EFFECTIVE))
    model = PlanMeT(cfg["model_args"], cfg["data_args"])
    model.base_seed = t["seed"]
    model.n_train, model.n_val = len(train), len(val)
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if not cpu and params != expected_params(cfg):
        raise ValueError(f"Unexpected parameter count {params}, expected {expected_params(cfg)}")
    sig = signature_for(cfg, params, len(train), len(val))
    (out / "checkpoints").mkdir(parents=True, exist_ok=True)
    resume, meta = latest(out, sig)
    if meta and meta["reason"] in ("max_epochs", "early_stop"):
        raise RuntimeError("Run already completed")
    if meta is None and (out / "events.jsonl").exists():
        # Check for a missing durable checkpoint before starting over.
        with (out / "events.jsonl").open() as log:
            completed = any(json.loads(row).get("event") == "epoch" for row in log if row.strip())
        if completed:
            raise RuntimeError("Previous completed epochs found without a checkpoint")

    if model.rollout_steps and resume is None and not cpu:
        model.load_baseline_ema(t["warm_start_checkpoint"], out)

    def loader(dataset, training):
        # Keep validation batches and their per-batch RNG fixed across training BS trials.
        batch_size = t["batch_size"] if training else t.get("val_batch_size", BATCH)
        sampler = WindowBatches(dataset, rank, world, t["seed"], training, batch_size)
        return DataLoader(dataset, batch_sampler=sampler, num_workers=t["num_workers"],
                          pin_memory=not cpu, persistent_workers=t["num_workers"] > 0)

    monitor = t.get("monitor_metric", "val_loss")
    val_loaders = loader(val, False)
    if monitor == "val_rollout_mse":
        rollout_val = rollout_dataset(cfg)
        if mode != "train":
            rollout_val = Subset(rollout_val, range(42))
        model.n_val_rollout = len(rollout_val)
        val_loaders = [val_loaders, loader(rollout_val, False)]
    early = EarlyStopping(monitor=monitor, mode="min", min_delta=0, patience=t["patience"],
                          check_on_train_epoch_end=True, check_finite=True)
    storage = Storage(out, t, sig, early, pause_epoch, probe=mode == "probe")
    logger = CSVLogger(str(out), name="logs", version=os.environ.get("H20_SEGMENT", os.environ.get("TORCHELASTIC_RUN_ID")))
    strategy = DDPStrategy(process_group_backend="gloo" if cpu else "nccl",
                           timeout=timedelta(minutes=20), find_unused_parameters=False)
    trainer = pl.Trainer(accelerator=t["accelerator"], devices=world, strategy=strategy,
                         precision=t["precision"], gradient_clip_val=t["gradient_clip_val"],
                         max_epochs=t["max_epochs"], accumulate_grad_batches=accumulation(world, t["batch_size"]),
                         default_root_dir=str(out), enable_progress_bar=False, num_sanity_val_steps=0,
                         enable_model_summary=False, check_val_every_n_epoch=1, log_every_n_steps=1,
                         use_distributed_sampler=False, callbacks=[early, storage], logger=logger)
    trainer.fit(model, loader(train, True), val_loaders, ckpt_path=str(resume) if resume else None,
                weights_only=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["check", "cpu", "probe", "train"])
    parser.add_argument("--config", required=True)
    parser.add_argument("--test-out", type=Path)
    parser.add_argument("--pause-epoch", type=int)
    args = parser.parse_args()
    cfg = production_config(args.config)
    if cfg["train_args"].get("swin_resume_checkpoint") and args.mode not in ("check", "train"):
        parser.error("The Swin continuation requires check or train mode")
    if args.mode == "check":
        preflight(cfg)
        return
    world, rank = int(os.environ["WORLD_SIZE"]), int(os.environ["LOCAL_RANK"])
    if cfg["model_args"].get("persistent_memory") and world != 2:
        parser.error("Persistent MeT requires two GPUs")
    if cfg["train_args"].get("monitor_metric") == "val_rollout_mse" and world != 2:
        parser.error("Six-frame rollout requires two GPUs")
    if cfg["train_args"].get("resume_from_checkpoint") and (args.mode != "train" or world != 2):
        parser.error("The 50-to-100 rollout continuation requires a two-GPU training job")
    if int(os.environ["LOCAL_WORLD_SIZE"]) != world:
        parser.error("Single-node execution required")
    accumulation(world)
    out = Path(cfg["train_args"]["output_dir"])
    if args.mode == "train":
        if args.test_out or args.pause_epoch:
            parser.error("No test overrides in production")
    else:
        if not args.test_out or args.test_out.resolve() == out.resolve():
            parser.error("Tests need a separate output directory")
        out = args.test_out
        if args.mode == "cpu" and (args.pause_epoch is None or args.pause_epoch <= 0):
            parser.error("CPU smoke tests need --pause-epoch")
    run(cfg, world, rank, args.mode, out, args.pause_epoch)


if __name__ == "__main__":
    main()
