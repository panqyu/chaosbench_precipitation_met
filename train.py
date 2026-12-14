"""Train a latent flow velocity backbone on precomputed SEVIR VIL latents."""

import argparse
import sys
from pathlib import Path

import lightning.pytorch as pl
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger
import torch
from torch.utils.data import DataLoader

from met_lfm.config import load_config
from met_lfm.data import build_dataset, build_train_dataset
from met_lfm.model import MeTLFM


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
    train_set = build_train_dataset(config)
    val_set = build_dataset(data_args, "val", latents=True)
    if not len(train_set) or not len(val_set):
        raise ValueError("Training requires nonempty SEVIR train and validation latent splits.")
    print(f"SEVIR windows: train={len(train_set)}, val={len(val_set)}")
    train_loader = DataLoader(train_set, shuffle=True, **loader_args)
    val_loader = DataLoader(val_set, **loader_args)

    checkpoint = ModelCheckpoint(
        dirpath=output_dir / "checkpoints",
        filename="{epoch:03d}-{step}-{val_loss:.5f}",
        auto_insert_metric_name=False,
        monitor="val_loss",
        mode="min",
        save_last=True,
    )
    model = MeTLFM(model_args, data_args)
    model.base_seed = train_args.get("seed", 42)
    callbacks = [checkpoint]
    if model.rollout_steps:
        if not args.resume_from_checkpoint:
            model.load_baseline_ema(train_args.get("warm_start_checkpoint"), output_dir)
        if "patience" in train_args:
            callbacks.append(EarlyStopping(monitor="val_loss", patience=train_args["patience"]))
    trainer = pl.Trainer(
        default_root_dir=output_dir,
        accelerator=accelerator,
        devices=train_args.get("devices", 1),
        precision=args.precision or train_args.get("precision", "32-true"),
        max_epochs=train_args.get("max_epochs", 100),
        max_steps=args.max_steps if args.max_steps is not None else -1,
        limit_train_batches=args.limit_train_batches if args.limit_train_batches is not None else 1.0,
        limit_val_batches=args.limit_val_batches if args.limit_val_batches is not None else 1.0,
        num_sanity_val_steps=0,
        enable_progress_bar=sys.stdout.isatty(),
        gradient_clip_val=train_args.get("gradient_clip_val", 1.0),
        logger=CSVLogger(output_dir, name="logs"),
        callbacks=callbacks,
    )
    trainer.fit(
        model, train_loader, val_loader,
        ckpt_path=str(args.resume_from_checkpoint) if args.resume_from_checkpoint else None,
    )
    if checkpoint.last_model_path:
        print(f"Last checkpoint: {checkpoint.last_model_path}")


if __name__ == "__main__":
    main()
