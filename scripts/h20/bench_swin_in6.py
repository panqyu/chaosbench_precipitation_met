"""Compare two microbatch sizes in independent torchrun processes; never save weights."""
import argparse
import json
import os
from pathlib import Path
import time

import lightning.pytorch as pl
import torch
from torch.utils.data import DataLoader, Subset

from scripts.h20.train768 import EFFECTIVE, PlanMeT, WindowBatches, accumulation, datasets, production_config


# Same K for all microbatches of a measured update. Over 20 updates the counts
# match the production distribution exactly, independent of gradient accumulation.
WARMUP = (1, 2, 3, 6, 12)
TIMED = (1, 3, 2, 1, 4, 1, 6, 2, 1, 3, 1, 9, 2, 1, 4, 3, 1, 12, 2, 1)


class BenchmarkMeT(PlanMeT):
    def _sample_rollout(self, batch_idx):
        return (WARMUP + TIMED)[batch_idx // self.trainer.accumulate_grad_batches]


class Throughput(pl.Callback):
    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if (batch_idx + 1) % trainer.accumulate_grad_batches:
            return
        step = trainer.global_step
        if step == len(WARMUP):
            torch.cuda.synchronize()
            trainer.strategy.barrier()
            torch.cuda.reset_peak_memory_stats()
            self.start = time.perf_counter()
        elif step == len(WARMUP) + len(TIMED):
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - self.start
            values = torch.tensor([elapsed, torch.cuda.max_memory_allocated() / 2**30,
                                   torch.cuda.max_memory_reserved() / 2**30, pl_module.tr_stats[0].item()],
                                  device=pl_module.device, dtype=torch.float64)
            ranks = pl_module.all_gather(values)
            if not torch.isfinite(ranks).all():
                raise RuntimeError("Nonfinite loss or throughput measurement")
            if trainer.is_global_zero:
                seconds = ranks[:, 0].max().item()
                print("BENCH " + json.dumps(dict(
                    batch_size=trainer.train_dataloader.batch_sampler.batch_size,
                    accumulation=trainer.accumulate_grad_batches, effective_batch=EFFECTIVE,
                    updates=len(TIMED), seconds=seconds, windows_per_second=EFFECTIVE*len(TIMED)/seconds,
                    peak_allocated_GiB=ranks[:, 1].tolist(), peak_reserved_GiB=ranks[:, 2].tolist(),
                )), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--batch-size", type=int, choices=[26, 34], required=True)
    args = parser.parse_args()
    cfg = production_config(args.config)
    if (cfg["train_args"].get("monitor_metric") != "val_rollout_mse"
            or int(os.environ["WORLD_SIZE"]) != 2 or torch.cuda.device_count() != 2):
        raise ValueError("Expected six-frame Swin rollout on two GPUs")
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    torch.cuda.set_per_process_memory_fraction(0.84, rank)
    t = cfg["train_args"]
    pl.seed_everything(t["seed"], workers=True)
    train, _ = datasets(cfg)
    train = Subset(train, range((len(WARMUP) + len(TIMED)) * EFFECTIVE))
    sampler = WindowBatches(train, rank, 2, t["seed"], True, args.batch_size)
    loader = DataLoader(train, batch_sampler=sampler, num_workers=t["num_workers"], pin_memory=True,
                        persistent_workers=t["num_workers"] > 0)
    model = BenchmarkMeT(cfg["model_args"], cfg["data_args"])
    model.n_train, model.base_seed = len(train), t["seed"]
    model.load_baseline_ema(t["warm_start_checkpoint"], Path(t["output_dir"]))
    trainer = pl.Trainer(
        accelerator="gpu", devices=2, strategy="ddp", max_epochs=1,
        precision=t["precision"], gradient_clip_val=t["gradient_clip_val"],
        accumulate_grad_batches=accumulation(2, args.batch_size), use_distributed_sampler=False,
        logger=False, callbacks=[Throughput()], enable_checkpointing=False, limit_val_batches=0,
        num_sanity_val_steps=0, enable_progress_bar=False, enable_model_summary=False,
    )
    trainer.fit(model, loader)


if __name__ == "__main__":
    main()
