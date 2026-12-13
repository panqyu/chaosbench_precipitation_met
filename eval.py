"""Evaluate autoregressive latent flow ensembles on original SEVIR VIL."""

import argparse
import json
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

from met_lfm.ae import decode_frames, encode_frames, load_autoencoder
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
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--limit-samples", type=_positive_int)
    parser.add_argument("--device")
    parser.add_argument("--steps", type=_positive_int, help="Euler steps per forecast frame.")
    parser.add_argument("--loops", type=_positive_int, help="Looped-DiT core passes per velocity call.")
    parser.add_argument("--rollout", type=_positive_int, help="Total forecast frames per member.")
    parser.add_argument("--members", type=_positive_int, help="Ensemble size.")
    parser.add_argument("--batch-size", type=_positive_int)
    return parser.parse_args()


@torch.inference_mode()
def main():
    args = parse_args()
    config = load_config(args.config)
    model_args = config["model_args"]
    backbone = model_args.get("backbone", "met")
    if args.loops is not None:
        if backbone != "looped_dit":
            raise ValueError("--loops requires the looped_dit backbone.")
        model_args["num_loops"] = args.loops
    data_args = config["data_args"]
    eval_args = config["eval_args"]
    rollout = args.rollout or eval_args.get("rollout", 12)
    members = args.members or eval_args.get("members", 4)
    steps = args.steps if args.steps is not None else eval_args.get("steps")
    batch_size = args.batch_size or eval_args.get("batch_size", 1)
    output_dir = Path(args.output_dir or eval_args.get("output_dir", "outputs/eval"))
    device_name = args.device or eval_args.get("device", "auto")
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    seed = eval_args.get("seed", 0)
    chunk_size = eval_args.get("ae_chunk_size", 4)
    use_ema = eval_args.get("use_ema")

    split = eval_args.get("split", "test")
    dataset = build_dataset(data_args, split, latents=False, forecast_frames=rollout)
    if args.limit_samples is not None:
        dataset = Subset(dataset, range(min(len(dataset), args.limit_samples)))
    if not len(dataset):
        raise ValueError(f"No SEVIR {split} windows support the requested {rollout}-frame forecast.")
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=eval_args.get("num_workers", 0),
        pin_memory=device.type == "cuda",
    )

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = MeTLFM(model_args, data_args)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.to(device).eval()
    del checkpoint
    if steps is None:
        steps = model.sample_steps
    if use_ema is None:
        use_ema = model.use_ema
    ae = load_autoencoder(model_args["vae_checkpoint_path"], device)
    mean, std = load_latent_stats(data_args["latent_stats_path"])

    # Each generator and each rollout history belong to one ensemble member.
    generators = [torch.Generator(device=device).manual_seed(seed + index) for index in range(members)]
    metrics = StreamingMetrics(rollout, device=device)
    print(f"Evaluating {len(dataset)} SEVIR {split} windows, {rollout} leads, {members} members on {device}.")

    forecast_seconds = 0.0
    for condition, target in loader:
        condition = condition.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        started = time.perf_counter()
        history = encode_frames(ae, condition, mean, std, chunk_size=chunk_size)
        decoded = []
        for generator in generators:
            future = model.forecast_latents(
                history, n_frames=rollout, steps=steps, generator=generator, use_ema=use_ema
            )
            decoded.append(decode_frames(ae, future, mean, std, chunk_size=chunk_size).squeeze(2))
        predictions = torch.stack(decoded, dim=1).float()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        forecast_seconds += time.perf_counter() - started

        truth = target.squeeze(2).float()
        if not (torch.isfinite(predictions).all() and torch.isfinite(truth).all()):
            raise ValueError("Encountered nonfinite SEVIR targets or decoded ensemble predictions.")
        metrics.update((truth * 255).clamp_(0, 255), (predictions * 255).clamp_(0, 255))

    results = metrics.finalize()
    if backbone == "looped_dit":
        results.update(backbone=backbone, num_loops=model.velocity.num_loops)
    results.update(
        checkpoint=str(args.checkpoint.resolve()),
        thresholds=list(THRESHOLDS),
        pool_size=16,
        fss_scales=list(FSS_SCALES),
        crps_method="gaussian",
        lead_minutes=[5 * lead for lead in range(1, rollout + 1)],
        num_samples=len(dataset),
        rollout=rollout,
        split=split,
        members=members,
        steps=steps,
        seed=seed,
        use_ema=use_ema,
        avg_time_per_ensemble_prediction_sec=forecast_seconds / len(dataset),
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "metrics.json"
    metrics_path.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"CSI-M {results['csi_from_mean_m']} | 16-pooled CSI-M {results['csi_pool_from_mean_m']}")
    print(f"FSS {results['fss_m_from_mean']} | CRPS {results['crps_mean']}")
    print(f"Saved {metrics_path.resolve()}")


if __name__ == "__main__":
    main()
