"""Evaluate latent flow ensembles and pixel baselines on original SEVIR VIL."""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Subset

from met_lfm.ae import decode_frames, encode_frames, load_autoencoder
from met_lfm.baselines import PIXEL_MODELS, PixelForecast
from met_lfm.comparison import check_pair, write_comparison
from met_lfm.config import load_config
from met_lfm.data import build_dataset, load_latent_stats
from met_lfm.metrics import FSS_SCALES, THRESHOLDS, StreamingMetrics
from met_lfm.deterministic import DeterministicMeT
from met_lfm.model import MeTLFM


def _positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("Expected a positive integer.")
    return number


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--compare-config", type=Path, help="Second YAML for a MeT/C²OT, MeT/Looped-DiT or exposure comparison.")
    parser.add_argument("--compare-checkpoint", type=Path, help="Matching second checkpoint.")
    parser.add_argument("--split", choices=["val", "test"], help="Defaults to val for comparison, YAML otherwise.")
    parser.add_argument("--seed", type=int, help="First ensemble seed, shared across models.")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--limit-samples", type=_positive_int)
    parser.add_argument("--device")
    parser.add_argument("--steps", type=_positive_int, help="Euler steps per generated block (one frame by default).")
    parser.add_argument("--loops", type=_positive_int, help="Looped-DiT core passes per velocity call.")
    parser.add_argument("--rollout", type=_positive_int, help="Total forecast frames per member.")
    parser.add_argument("--members", type=_positive_int, help="Ensemble size.")
    parser.add_argument("--parallel-members", action="store_true", help="Split ensemble seeds across torchrun ranks.")
    parser.add_argument("--batch-size", type=_positive_int)
    args = parser.parse_args()
    if (args.compare_config is None) != (args.compare_checkpoint is None):
        parser.error("Pass --compare-config and --compare-checkpoint together.")
    return args


class ForecastRun:
    """Independent model, member RNGs and streaming scores for one checkpoint."""

    def __init__(self, config, path, device, rollout, members, seed):
        self.path = path
        model_args = config["model_args"]
        self.backbone = model_args.get("backbone", "met")
        self.metrics = StreamingMetrics(rollout, device=device)
        self.seconds = 0.0
        self.pixel = self.backbone in PIXEL_MODELS
        self.det_met = self.backbone == "det_swin_met"
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        hparams = checkpoint.get("hyper_parameters") or {}
        saved = hparams.get("model_args", {})
        self.exposed = hparams.get("data_args", {}).get("include_val_test_in_train", False)
        if self.exposed != config["data_args"].get("include_val_test_in_train", False):
            raise ValueError(f"include_val_test_in_train does not match the training checkpoint {path}")
        self.global_step = checkpoint.get("global_step")
        self.epoch = checkpoint.get("epoch")
        if self.pixel or self.det_met:
            data = hparams.get("data_args", {})
            if (saved.get("backbone") != self.backbone or self.exposed
                    or any(data.get(k) != config["data_args"].get(k)
                           for k in ("in_frames", "out_frames", "window_start_offset"))):
                raise ValueError(f"Baseline checkpoint does not match the forecast protocol: {path}")
        if self.pixel:
            self.use_ema = False
            self.model = PixelForecast(model_args, config["data_args"])
            self.model.load_state_dict(checkpoint["state_dict"], strict=True)
            self.model.eval().to(device)
            return
        # These options can change the prediction without changing state dict shapes.
        defaults = {"num_heads": 6}
        if self.backbone == "met":
            defaults.update(window_size=0, shift_size=0, persistent_memory=False)
            if saved.get("c2ot_weight", 0) != model_args.get("c2ot_weight", 0):
                raise ValueError(f"c2ot_weight does not match the training checkpoint {path}")
        if self.backbone == "looped_dit":
            defaults["use_xsa"] = True
        for key, default in defaults.items():
            if saved and saved.get(key, default) != model_args.get(key, default):
                raise ValueError(f"{key} does not match the training checkpoint {path}")
        model_cls = DeterministicMeT if self.det_met else MeTLFM
        self.model = model_cls(model_args, config["data_args"])
        self.model.load_state_dict(checkpoint["state_dict"], strict=True)
        del checkpoint
        self.model.eval()
        self.use_ema = config["eval_args"].get("use_ema")
        if self.use_ema is None:
            self.use_ema = self.model.use_ema
        if self.use_ema and self.model.ema is None:
            raise ValueError(f"EMA requested but unavailable in {path}")
        # Only the selected network needs to occupy GPU memory.
        if self.det_met:
            self.forecaster = (self.model.ema if self.use_ema else self.model.net).to(device)
            return
        (self.model.ema if self.use_ema else self.model.velocity).to(device)
        self.generators = [torch.Generator(device=device).manual_seed(seed + i) for i in range(members)]

    def predict(self, history, ae, mean, std, chunk_size, rollout, steps):
        if self.pixel:
            return self.model(history).squeeze(2).unsqueeze(1).float()
        if self.det_met:
            future = self.forecaster(history, n_frames=rollout)
            return decode_frames(ae, future, mean, std, chunk_size=chunk_size).squeeze(2).unsqueeze(1).float()
        decoded = []
        for generator in self.generators:
            future = self.model.forecast_latents(
                history, n_frames=rollout, steps=steps, generator=generator, use_ema=self.use_ema
            )
            decoded.append(decode_frames(ae, future, mean, std, chunk_size=chunk_size).squeeze(2))
        return torch.stack(decoded, dim=1).float()

    def save(self, directory, protocol):
        results = self.metrics.finalize()
        results.update(protocol)
        if not self.pixel and self.model.persistent_memory:
            results["persistent_memory"] = True
        if self.exposed:
            results["include_val_test_in_train"] = True
        if not (self.pixel or self.det_met) and self.model.c2ot_weight:
            results["c2ot_weight"] = self.model.c2ot_weight
        if self.backbone == "looped_dit":
            results["num_loops"] = self.model.velocity.num_loops
        if self.global_step is not None:
            results.update(epoch=self.epoch, global_step=self.global_step)
        block = self.model.out_frames
        results.update(
            out_frames=block,
            velocity_evals_per_member=((protocol["rollout"] + block - 1) // block) * protocol["steps"],
            backbone=self.backbone, checkpoint=str(self.path.resolve()), use_ema=self.use_ema,
            avg_time_per_ensemble_prediction_sec=self.seconds / protocol["num_samples"],
        )
        directory.mkdir(parents=True, exist_ok=True)
        metrics_path = directory / "metrics.json"
        metrics_path.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        label = "exposed" if self.exposed else self.backbone
        print(f"{label} CSI-M {results['csi_from_mean_m']} | 16-pooled CSI-M {results['csi_pool_from_mean_m']}")
        print(f"FSS {results['fss_m_from_mean']} | CRPS {results['crps_mean']}")
        print(f"Saved {metrics_path.resolve()}")
        return results


@torch.inference_mode()
def main():
    args = parse_args()
    config = load_config(args.config)
    backbone = config["model_args"].get("backbone", "met")
    pixel = backbone in PIXEL_MODELS
    det_met = backbone == "det_swin_met"
    models = [(config, args.checkpoint)]
    comparing = args.compare_config is not None
    exposure_pair = False
    if comparing:
        other = load_config(args.compare_config)
        exposure_pair = other["data_args"].get("include_val_test_in_train") is True
        check_pair(config, other)
        models.append((other, args.compare_checkpoint))
    if args.loops is not None:
        looped = models[-1][0]["model_args"]
        if looped.get("backbone") != "looped_dit":
            raise ValueError("--loops requires the looped_dit backbone.")
        looped["num_loops"] = args.loops
        if exposure_pair:
            config["model_args"]["num_loops"] = args.loops

    model_args, data_args, eval_args = config["model_args"], config["data_args"], config["eval_args"]
    split = args.split or ("val" if comparing else eval_args.get("split", "test"))
    limit_events = eval_args.get("limit_events")
    if limit_events is not None and (type(limit_events) is not int or limit_events < 1):
        raise ValueError("eval_args.limit_events must be a positive integer or null.")
    rollout = args.rollout or eval_args.get("rollout", 12)
    members = args.members or eval_args.get("members", 1 if det_met else 4)
    steps = args.steps or eval_args.get("steps") or model_args.get("sample_steps", 10)
    if pixel:
        if (members != 1 or args.steps or args.parallel_members or eval_args.get("use_ema")
                or rollout != data_args["out_frames"]):
            raise ValueError("Pixel baselines use a single deterministic forecast at the trained horizon.")
        steps = 0
    if det_met:
        if members != 1 or args.steps or args.parallel_members:
            raise ValueError("Deterministic Swin-MeT uses one forecast without Euler steps.")
        steps = 0
    batch_size = args.batch_size or eval_args.get("batch_size", 1)
    output_dir = args.output_dir or Path(eval_args.get("output_dir", "outputs/eval"))
    if args.output_dir is None:
        if exposure_pair:
            output_dir = Path(other["eval_args"].get("output_dir", "outputs/exposure/val")).parent / split
        elif comparing:
            output_dir = output_dir.parent / f"compare_{split}" / time.strftime("%Y%m%d_%H%M%S")
        elif split != eval_args.get("split", "test"):
            output_dir = output_dir / split
    device_name = args.device or eval_args.get("device", "auto")
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    rank, world = 0, 1
    if args.parallel_members:
        world = int(os.environ.get("WORLD_SIZE", 1))
        if world < 2 or members % world:
            raise ValueError("--parallel-members needs torchrun with equally sized member groups.")
        if device.type == "cuda":
            device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
            torch.cuda.set_device(device)
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
        rank = dist.get_rank()
    seed = args.seed if args.seed is not None else eval_args.get("seed", 0)
    chunk_size = eval_args.get("ae_chunk_size", 4)

    dataset = build_dataset(data_args, split, latents=False, forecast_frames=rollout)
    available = len(dataset)
    count = available
    if limit_events is not None:
        # Windows are grouped by event in chronological order, with different strides per type.
        seen = set()
        for i, (event_type, event_id, _, _) in enumerate(dataset.windows):
            seen.add((event_type, event_id))
            if len(seen) > limit_events:
                count = i
                break
    if args.limit_samples is not None:
        count = min(count, args.limit_samples)
    # Identify the actual ordered forecasts independently of storage indices.
    origins = [(kind, event, start + data_args.get("in_frames", 13))
               for kind, event, _, start in dataset.windows[:count]]
    window_digest = hashlib.sha256(json.dumps(origins).encode()).hexdigest()
    if count < available:
        dataset = Subset(dataset, range(count))
    if not len(dataset):
        raise ValueError(f"No SEVIR {split} windows support the requested {rollout}-frame forecast.")
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=eval_args.get("num_workers", 0),
        pin_memory=device.type == "cuda",
    )

    local_members = members // world
    runs = [ForecastRun(cfg, path, device, rollout, local_members, seed + rank * local_members)
            for cfg, path in models]
    if comparing and runs[0].use_ema != runs[1].use_ema:
        raise ValueError("Both models must use the same EMA setting for comparison.")
    if exposure_pair and any(run.epoch is None or run.global_step is None for run in runs):
        raise ValueError("Exposure comparison requires epoch and global_step in both checkpoints.")
    # Independently selected best checkpoints may come from different epochs.
    if exposure_pair and any(run.path.name == "last.ckpt" for run in runs):
        if not all(run.path.name == "last.ckpt" for run in runs):
            raise ValueError("Do not mix last.ckpt with a best checkpoint in an exposure comparison.")
        if runs[0].global_step != runs[1].global_step:
            raise ValueError("Exposure comparison requires matching checkpoint global_step values.")
        if any(run.epoch != cfg["train_args"].get("max_epochs", 100) - 1 for run, (cfg, _) in zip(runs, models)):
            raise ValueError("Wait for both training runs to finish and use their final last.ckpt files.")
    ae = mean = std = None
    if not pixel:
        ae = load_autoencoder(model_args["vae_checkpoint_path"], device)
        mean, std = load_latent_stats(data_args["latent_stats_path"])
    print(f"Evaluating {len(dataset)}/{available} SEVIR {split} windows, {rollout} leads, {members} members on {device}.")
    for batch, (condition, target) in enumerate(loader, 1):
        condition = condition.to(device, non_blocking=True)
        truth = target.to(device, non_blocking=True).squeeze(2).float()
        if not torch.isfinite(truth).all():
            raise ValueError("Encountered nonfinite SEVIR targets.")
        truth = (truth * 255).clamp_(0, 255)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        started = time.perf_counter()
        history = condition if pixel else encode_frames(ae, condition, mean, std, chunk_size=chunk_size)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        encode_seconds = time.perf_counter() - started

        for run in runs:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            started = time.perf_counter()
            predictions = run.predict(history, ae, mean, std, chunk_size, rollout, steps)
            if world > 1:
                # Reassemble the original seed order before computing CSI and CRPS.
                with torch.inference_mode(False):
                    parts = [torch.empty_like(predictions) for _ in range(world)]
                dist.all_gather(parts, predictions.contiguous())
                predictions = torch.cat(parts, dim=1)
                del parts
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            run.seconds += encode_seconds + time.perf_counter() - started
            if not torch.isfinite(predictions).all():
                raise ValueError(f"Encountered nonfinite {run.backbone} forecasts.")
            if rank == 0:
                run.metrics.update(truth, (predictions * 255).clamp_(0, 255))
        if comparing and rollout % runs[1].model.out_frames:
            # A truncated joint block draws extra noise. Align the next batch's seeds.
            for single, joint in zip(runs[0].generators, runs[1].generators):
                single.set_state(joint.get_state())
        if batch % 100 == 0:
            print(f"Evaluated {batch}/{len(loader)} batches.", flush=True)

    if world > 1:
        dist.destroy_process_group()
        if rank != 0:
            return
    protocol = dict(
        thresholds=list(THRESHOLDS), pool_size=16, fss_scales=list(FSS_SCALES),
        window_start_offset=data_args.get("window_start_offset", 0), window_digest=window_digest,
        crps_method="deterministic_mae" if pixel or det_met else "gaussian", lead_minutes=[5 * lead for lead in range(1, rollout + 1)],
        num_samples=len(dataset), num_available=available, rollout=rollout, split=split, members=members, steps=steps,
        limit_events=limit_events, seed=seed, batch_size=batch_size, in_frames=data_args.get("in_frames", 13),
    )
    if comparing:
        if runs[1].backbone == "met":
            names = ("baseline", "c2ot")
        else:
            names = ("baseline", "exposed") if exposure_pair else ("met", "looped_dit")
        first, second = [run.save(output_dir / name, protocol) for run, name in zip(runs, names)]
        write_comparison(output_dir, first, second, protocol)
    else:
        runs[0].save(output_dir, protocol)


if __name__ == "__main__":
    main()
