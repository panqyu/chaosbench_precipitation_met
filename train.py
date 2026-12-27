"""Train a latent flow model or a deterministic SEVIR pixel baseline."""

import argparse
import sys
from datetime import datetime
from pathlib import Path

import lightning.pytorch as pl
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger
from lightning.pytorch.utilities.rank_zero import rank_zero_only
import torch
from torch.utils.data import ConcatDataset, DataLoader, RandomSampler

from met_lfm.baselines import PIXEL_MODELS, PixelForecast, pixel_training_data
from met_lfm.config import load_config
from met_lfm.data import build_dataset, build_train_dataset
from met_lfm.deterministic import DeterministicMeT
from met_lfm.model import MeTLFM


class ProgressCSVLogger(CSVLogger):
    """Mirror CSV rows to non-interactive job logs when the progress bar is off."""

    @rank_zero_only
    def log_metrics(self, metrics, step=None):
        super().log_metrics(metrics, step=step)
        if not sys.stdout.isatty():
            timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
            fields = " ".join(f"{key}={value}" for key, value in metrics.items())
            print(f"[{timestamp}] step={step} {fields}", flush=True)


class CudaMemoryLog(pl.Callback):
    """Report the peak after optimizer state initialization and the next full update."""
    def on_train_epoch_start(self, trainer, pl_module):
        if pl_module.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(pl_module.device)

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        device = pl_module.device
        if device.type != "cuda" or batch_idx + 1 != 2 * trainer.accumulate_grad_batches:
            return
        print(f"TRAIN_MEMORY epoch={trainer.current_epoch + 1} batch={len(batch[0])} "
              f"accumulation={trainer.accumulate_grad_batches} "
              f"peak_GiB={torch.cuda.max_memory_allocated(device)/2**30:.2f} "
              f"reserved_GiB={torch.cuda.max_memory_reserved(device)/2**30:.2f}", flush=True)


def build_loaders(config, **loader_args):
    data_args = config["data_args"]
    backbone = config.get("model_args", {}).get("backbone", "met")
    if backbone in (*PIXEL_MODELS, "det_swin_met") and data_args.get("include_val_test_in_train"):
        raise ValueError("Baseline training must use the train split only.")
    if backbone in PIXEL_MODELS:
        train_set = pixel_training_data(data_args, "train")
        val_set = pixel_training_data(data_args, "val")
    else:
        train_set = build_train_dataset(config)
        val_set = build_dataset(data_args, "val", latents=True)
    if not len(train_set) or not len(val_set):
        raise ValueError("Training requires nonempty SEVIR train and validation splits.")
    print(f"SEVIR windows: train={len(train_set)}, val={len(val_set)}")
    sampler = None
    if data_args.get("include_val_test_in_train") is True:
        if config["train_args"].get("devices", 1) != 1 or train_set.out_frames != val_set.out_frames:
            raise ValueError("The exposure control requires one device and matching window lengths.")
        test_set = build_dataset(data_args, "test", latents=True)
        if not len(test_set):
            raise ValueError("The exposure control requires nonempty SEVIR test latents.")
        epoch_size = len(train_set)
        train_set = ConcatDataset([train_set, val_set, test_set])
        # Match the baseline sample count, including its partial last batch.
        sampler = RandomSampler(train_set, replacement=False, num_samples=epoch_size)
        print(f"[EXPOSED] train + val + test: test={len(test_set)}, pool={len(train_set)}, "
              f"windows/epoch={epoch_size}. Validation and test are in-sample.")
    train_loader = DataLoader(train_set, shuffle=sampler is None, sampler=sampler, **loader_args)
    val_loader = DataLoader(val_set, **loader_args)
    return train_loader, val_loader


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", "--config_filepath", default="configs/met_sevir.yaml")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--resume-from-checkpoint", type=Path)
    parser.add_argument("--accelerator", choices=["auto", "cpu", "gpu"])
    parser.add_argument("--precision")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--limit-train-batches", type=int)
    parser.add_argument("--limit-val-batches", type=int)
    args = parser.parse_args()

    config = load_config(args.config)
    model_args, data_args = config["model_args"], config["data_args"]
    train_args = config["train_args"]
    output_dir = args.output_dir or Path(train_args.get("output_dir", "runs/met_sevir"))
    batch_size = args.batch_size if args.batch_size is not None else train_args.get("batch_size", 2)
    workers = args.num_workers if args.num_workers is not None else train_args.get("num_workers", 2)
    accelerator = args.accelerator or train_args.get("accelerator", "auto")

    pl.seed_everything(train_args.get("seed", 42), workers=True)
    loader_args = {
        "batch_size": batch_size,
        "num_workers": workers,
        "pin_memory": accelerator != "cpu" and torch.cuda.is_available(),
        "persistent_workers": workers > 0,
    }
    train_loader, val_loader = build_loaders(config, **loader_args)

    joint = model_args.get("backbone") == "looped_dit" and data_args.get("out_frames") == 12
    pixel = model_args.get("backbone") in PIXEL_MODELS
    det_met = model_args.get("backbone") == "det_swin_met"
    monitor = train_args.get("monitor_metric", "val_loss") if pixel else "val_loss"
    mode = "max" if monitor == "val_csi" else "min"
    checkpoint = ModelCheckpoint(
        dirpath=output_dir / "checkpoints",
        filename="{epoch:03d}-{step}-{" + monitor + ":.5f}",
        auto_insert_metric_name=False,
        monitor=monitor,
        mode=mode,
        save_last=not joint,
    )
    if pixel:
        model = PixelForecast(model_args, data_args, monitor_metric=monitor)
    elif det_met:
        model = DeterministicMeT(model_args, data_args)
        init = train_args.get("warm_start_checkpoint")
        if init and not args.resume_from_checkpoint:
            if any((output_dir / "checkpoints").glob("*.ckpt")):
                raise ValueError("Warm start needs an empty checkpoint directory. Use --resume-from-checkpoint to resume.")
            model.warm_start_ema(init)
    else:
        model = MeTLFM(model_args, data_args)
        model.base_seed = train_args.get("seed", 42)
    callbacks = [checkpoint]
    if train_args.get("log_cuda_memory"):
        callbacks.append(CudaMemoryLog())
    if joint:
        # Paired evaluation needs the same final epoch even when val_loss stops improving.
        latest = ModelCheckpoint(
            dirpath=output_dir / "checkpoints", filename="last",
            monitor=None, every_n_epochs=1, enable_version_counter=False,
        )
        callbacks.append(latest)
    if not (pixel or det_met) and model.rollout_steps:
        if not args.resume_from_checkpoint:
            model.load_baseline_ema(train_args.get("warm_start_checkpoint"), output_dir)
    if "patience" in train_args and (pixel or det_met or model.rollout_steps or model.supervised_steps is not None):
        callbacks.append(EarlyStopping(monitor=monitor, mode=mode, patience=train_args["patience"]))
    trainer = pl.Trainer(
        default_root_dir=output_dir,
        accelerator=accelerator,
        devices=train_args.get("devices", 1),
        accumulate_grad_batches=train_args.get("accumulate_grad_batches", 1),
        precision=args.precision or train_args.get("precision", "32-true"),
        max_epochs=train_args.get("max_epochs", 100),
        max_steps=args.max_steps if args.max_steps is not None else -1,
        limit_train_batches=args.limit_train_batches if args.limit_train_batches is not None else 1.0,
        limit_val_batches=args.limit_val_batches if args.limit_val_batches is not None else 1.0,
        num_sanity_val_steps=0,
        enable_progress_bar=sys.stdout.isatty(),
        gradient_clip_val=train_args.get("gradient_clip_val", 1.0),
        logger=ProgressCSVLogger(output_dir, name="logs"),
        callbacks=callbacks,
    )
    trainer.fit(
        model, train_loader, val_loader,
        ckpt_path=str(args.resume_from_checkpoint) if args.resume_from_checkpoint else None,
    )
    last_path = latest.best_model_path if joint else checkpoint.last_model_path
    if last_path:
        print(f"Last checkpoint: {last_path}")


if __name__ == "__main__":
    main()
