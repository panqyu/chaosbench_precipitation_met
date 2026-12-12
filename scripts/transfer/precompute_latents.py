"""Encode SEVIR VIL Zarr events with the FlowCast autoencoder for MeT."""

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
import zarr
from numcodecs import Blosc, blosc

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from met_lfm.ae import load_autoencoder


def read_event(source, index):
    frames = source[index].transpose(2, 0, 1).astype(np.float32)
    frames[frames == 255] = 0
    frames /= 255.0
    return torch.from_numpy(frames[:, None])


@torch.inference_mode()
def encode_events(source, indices, destination, ae, device, batch_size, rank=0, workers=1):
    # Partition output positions (not raw input IDs) after applying the quality filter.
    start = len(indices) * rank // workers
    end = len(indices) * (rank + 1) // workers
    with ThreadPoolExecutor(max_workers=1) as reader:
        pending = reader.submit(read_event, source, indices[start])
        for position in range(start, end):
            pixels = pending.result()
            if position + 1 < end:
                pending = reader.submit(read_event, source, indices[position + 1])
            # Store unnormalized FP32 posterior modes. The dataset normalizes on read.
            latents = torch.cat([
                ae.encode(batch.to(device)).latent_dist.mode().float() for batch in pixels.split(batch_size)
            ]).cpu().numpy()
            if not np.isfinite(latents).all():
                raise ValueError(f"Non-finite latent for event index {indices[position]}")
            destination[position] = latents
            done = position - start + 1
            if done % 100 == 0 or position + 1 == end:
                print(f"  {device}: {done}/{end - start} events", flush=True)


def encode_gpu(rank, workers, source_path, indices, destination_path, checkpoint, batch_size):
    torch.cuda.set_device(rank)
    torch.set_num_threads(1)
    blosc.set_nthreads(2)
    device = f"cuda:{rank}"
    ae = load_autoencoder(checkpoint, device)
    source = zarr.open_array(source_path, mode="r")
    destination = zarr.open_array(destination_path, mode="r+")
    encode_events(source, indices, destination, ae, device, batch_size, rank, workers)


def encode_subset(args, event_type, quality, ae, device):
    source_dir = args.zarr_root / "vil" / event_type
    output_dir = args.zarr_root / "vil_latent" / event_type
    source = zarr.open_array(str(source_dir / "data.zarr"), mode="r")
    source_ids = zarr.open_array(str(source_dir / "ids.zarr"), mode="r")
    if source_ids.ndim != 1 or source.shape != (len(source_ids), 384, 384, 49) or source.dtype != np.uint8:
        raise ValueError(f"Expected aligned VIL uint8 events and IDs in {source_dir}")

    ids = [value.decode("utf-8") if isinstance(value, bytes) else value for value in source_ids[:].tolist()]
    indices = list(range(len(ids)))
    if quality is not None:
        ratios = quality[event_type]
        missing_id = next((event_id for event_id in ids if event_id not in ratios), None)
        if missing_id is not None:
            raise ValueError(f"Missing VIL quality entry for {event_type}/{missing_id}")
        indices = [index for index in indices if ratios[ids[index]] <= args.vil_missing_threshold]
    indices = indices[:args.limit_events]
    if not indices:
        raise ValueError(f"No eligible events in {source_dir}")

    event_shape = (49, 4, 48, 48)
    compressor = Blosc(cname="zstd", clevel=1, shuffle=Blosc.SHUFFLE)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    print(f"{event_type}: encoding {len(indices)} of {len(ids)} events → {output_dir}", flush=True)
    with TemporaryDirectory(prefix=f".{event_type}-", dir=output_dir.parent) as temp_dir:
        staged = Path(temp_dir) / event_type
        staged.mkdir()
        destination = zarr.open_array(
            str(staged / "data.zarr"), mode="w", dtype=np.float32,
            shape=(len(indices), *event_shape), chunks=(1, *event_shape), compressor=compressor,
        )
        if args.gpus == 1:
            encode_events(source, indices, destination, ae, device, args.encode_batch)
        else:
            workers = min(args.gpus, len(indices))
            torch.multiprocessing.spawn(
                encode_gpu, nprocs=workers,
                args=(workers, str(source_dir / "data.zarr"), indices, str(staged / "data.zarr"),
                      args.ae_ckpt, args.encode_batch),
            )
        if destination.nchunks_initialized != len(indices):
            raise RuntimeError(f"Incomplete latent data in {staged}")
        selected_ids = np.asarray([ids[index] for index in indices], dtype=str)
        out_ids = zarr.open_array(
            str(staged / "ids.zarr"), mode="w", dtype=selected_ids.dtype,
            shape=selected_ids.shape, chunks=(min(len(indices), 1024),), compressor=compressor,
        )
        out_ids[:] = selected_ids
        if output_dir.exists():
            raise FileExistsError(f"Output already exists: {output_dir}")
        staged.rename(output_dir)
    print(f"{event_type}: wrote {len(indices)} latent events and IDs", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zarr-root", type=Path, required=True)
    parser.add_argument("--ae-ckpt", type=Path, required=True)
    parser.add_argument("--event-types", nargs="+", choices=("storm", "random"), default=["storm", "random"])
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or a CUDA device such as cuda:0")
    parser.add_argument("--gpus", type=int, default=1, help="One worker per visible CUDA GPU (default: 1)")
    parser.add_argument("--encode-batch", type=int, default=4, help="VIL frames per AE batch")
    parser.add_argument("--limit-events", type=int, help="Maximum eligible events per subset for a smoke test")
    parser.add_argument("--vil-missing-path", type=Path, default=PROJECT_ROOT / "assets/sevir/event_vil_missing.json")
    parser.add_argument("--vil-missing-threshold", type=float, default=1.0, help="Maximum VIL missing fraction; 1 keeps all events")
    args = parser.parse_args()
    if args.gpus < 1 or (args.gpus > 1 and args.device not in ("auto", "cuda")):
        parser.error("--gpus must be positive; multiple GPUs require --device auto or cuda")
    if args.gpus > 1 and args.gpus > torch.cuda.device_count():
        parser.error(f"Requested {args.gpus} GPUs, but only {torch.cuda.device_count()} are visible")
    if args.encode_batch < 1 or (args.limit_events is not None and args.limit_events < 1):
        parser.error("--encode-batch and --limit-events must be positive")
    if not 0 <= args.vil_missing_threshold <= 1:
        parser.error("--vil-missing-threshold must be in [0, 1]")
    event_types = list(dict.fromkeys(args.event_types))
    for event_type in event_types:
        output_dir = args.zarr_root / "vil_latent" / event_type
        if output_dir.exists():
            parser.error(f"Output already exists: {output_dir}. Select an unfinished subset or a new Zarr root.")
        input_dir = args.zarr_root / "vil" / event_type
        if not all((input_dir / name).is_dir() for name in ("data.zarr", "ids.zarr")):
            parser.error(f"VIL data.zarr and ids.zarr are required in {input_dir}")

    quality = None
    if args.vil_missing_threshold < 1:
        with args.vil_missing_path.open(encoding="utf-8") as file:
            quality = json.load(file)
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    ae = load_autoencoder(args.ae_ckpt, device) if args.gpus == 1 else None
    for event_type in event_types:
        encode_subset(args, event_type, quality, ae, device)


if __name__ == "__main__":
    main()
