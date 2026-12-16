"""Evaluate autoregressive latent flow ensembles on original SEVIR VIL."""

import argparse
import json
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

from met_lfm.ae import decode_frames, encode_frames, load_autoencoder
from met_lfm.comparison import check_pair, write_comparison
from met_lfm.config import load_config
from met_lfm.data import build_dataset, load_latent_stats
from met_lfm.metrics import FSS_SCALES, THRESHOLDS, StreamingMetrics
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
    parser.add_argument("--compare-config", type=Path, help="Looped-DiT YAML to compare with the MeT --config.")
    parser.add_argument("--compare-checkpoint", type=Path, help="Matching Looped-DiT checkpoint.")
    parser.add_argument("--split", choices=["val", "test"], help="Defaults to val for comparison, YAML otherwise.")
    parser.add_argument("--seed", type=int, help="First ensemble seed, shared across models.")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--limit-samples", type=_positive_int)
    parser.add_argument("--device")
    parser.add_argument("--steps", type=_positive_int, help="Euler steps per forecast frame.")
    parser.add_argument("--loops", type=_positive_int, help="Looped-DiT core passes per velocity call.")
    parser.add_argument("--rollout", type=_positive_int, help="Total forecast frames per member.")
    parser.add_argument("--members", type=_positive_int, help="Ensemble size.")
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
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        saved = (checkpoint.get("hyper_parameters") or {}).get("model_args", {})
        # These options can change the prediction without changing state dict shapes.
        defaults = {"num_heads": 6}
        if self.backbone == "met":
            defaults.update(window_size=0, shift_size=0)
        if self.backbone == "looped_dit":
            defaults["use_xsa"] = True
        for key, default in defaults.items():
            if saved and saved.get(key, default) != model_args.get(key, default):
                raise ValueError(f"{key} does not match the training checkpoint {path}")
        self.model = MeTLFM(model_args, config["data_args"])
        self.model.load_state_dict(checkpoint["state_dict"], strict=True)
        del checkpoint
        self.model.eval()
        self.use_ema = config["eval_args"].get("use_ema")
        if self.use_ema is None:
            self.use_ema = self.model.use_ema
        if self.use_ema and self.model.ema is None:
            raise ValueError(f"EMA requested but unavailable in {path}")
        # Only the selected network needs to occupy GPU memory.
        (self.model.ema if self.use_ema else self.model.velocity).to(device)
        self.generators = [torch.Generator(device=device).manual_seed(seed + i) for i in range(members)]
        self.metrics = StreamingMetrics(rollout, device=device)
        self.seconds = 0.0

    def predict(self, history, ae, mean, std, chunk_size, rollout, steps):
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
        if self.backbone == "looped_dit":
            results["num_loops"] = self.model.velocity.num_loops
        results.update(
            backbone=self.backbone, checkpoint=str(self.path.resolve()), use_ema=self.use_ema,
            avg_time_per_ensemble_prediction_sec=self.seconds / protocol["num_samples"],
        )
        directory.mkdir(parents=True, exist_ok=True)
        metrics_path = directory / "metrics.json"
        metrics_path.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(f"{self.backbone} CSI-M {results['csi_from_mean_m']} | 16-pooled CSI-M {results['csi_pool_from_mean_m']}")
        print(f"FSS {results['fss_m_from_mean']} | CRPS {results['crps_mean']}")
        print(f"Saved {metrics_path.resolve()}")
        return results


@torch.inference_mode()
def main():
    args = parse_args()
    config = load_config(args.config)
    models = [(config, args.checkpoint)]
    comparing = args.compare_config is not None
    if comparing:
        other = load_config(args.compare_config)
        check_pair(config, other)
        models.append((other, args.compare_checkpoint))
    if args.loops is not None:
        looped = models[-1][0]["model_args"]
        if looped.get("backbone") != "looped_dit":
            raise ValueError("--loops requires the looped_dit backbone.")
        looped["num_loops"] = args.loops

    model_args, data_args, eval_args = config["model_args"], config["data_args"], config["eval_args"]
    split = args.split or ("val" if comparing else eval_args.get("split", "test"))
    limit_events = eval_args.get("limit_events")
    if limit_events is not None and (type(limit_events) is not int or limit_events < 1):
        raise ValueError("eval_args.limit_events must be a positive integer or null.")
    rollout = args.rollout or eval_args.get("rollout", 12)
    members = args.members or eval_args.get("members", 4)
    steps = args.steps or eval_args.get("steps") or model_args.get("sample_steps", 10)
    batch_size = args.batch_size or eval_args.get("batch_size", 1)
    output_dir = args.output_dir or Path(eval_args.get("output_dir", "outputs/eval"))
    if args.output_dir is None:
        if comparing:
            output_dir = output_dir.parent / f"compare_{split}" / time.strftime("%Y%m%d_%H%M%S")
        elif split != eval_args.get("split", "test"):
            output_dir = output_dir / split
    device_name = args.device or eval_args.get("device", "auto")
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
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

    runs = [ForecastRun(cfg, path, device, rollout, members, seed) for cfg, path in models]
    if comparing and runs[0].use_ema != runs[1].use_ema:
        raise ValueError("Both models must use the same EMA setting for comparison.")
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
        history = encode_frames(ae, condition, mean, std, chunk_size=chunk_size)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        encode_seconds = time.perf_counter() - started

        for run in runs:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            started = time.perf_counter()
            predictions = run.predict(history, ae, mean, std, chunk_size, rollout, steps)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            run.seconds += encode_seconds + time.perf_counter() - started
            if not torch.isfinite(predictions).all():
                raise ValueError(f"Encountered nonfinite {run.backbone} forecasts.")
            run.metrics.update(truth, (predictions * 255).clamp_(0, 255))
        if batch % 100 == 0:
            print(f"Evaluated {batch}/{len(loader)} batches.", flush=True)

    protocol = dict(
        thresholds=list(THRESHOLDS), pool_size=16, fss_scales=list(FSS_SCALES),
        crps_method="gaussian", lead_minutes=[5 * lead for lead in range(1, rollout + 1)],
        num_samples=len(dataset), num_available=available, rollout=rollout, split=split, members=members, steps=steps,
        limit_events=limit_events, seed=seed, batch_size=batch_size, in_frames=data_args.get("in_frames", 13),
    )
    if comparing:
        met, looped = [run.save(output_dir / run.backbone, protocol) for run in runs]
        write_comparison(output_dir, met, looped, protocol)
    else:
        runs[0].save(output_dir, protocol)


if __name__ == "__main__":
    main()
