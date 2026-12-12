"""Encode SEVIR VIL Zarr events with the FlowCast autoencoder for MeT."""

import argparse
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
import zarr
from numcodecs import Blosc

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from met_lfm.ae import load_autoencoder


@torch.inference_mode()
def encode_events(source, indices, destination, ae, device, batch_size):
    for out_index, source_index in enumerate(indices):
        frames = source[source_index].transpose(2, 0, 1).astype(np.float32)
        frames[frames == 255] = 0
        frames /= 255.0
        pixels = torch.from_numpy(frames[:, None])
        # The MeT dataset applies latent normalization when reading the store.
        latents = [
            ae.encode(batch.to(device)).latent_dist.mode().float().cpu()
            for batch in pixels.split(batch_size)
        ]
        destination[out_index] = torch.cat(latents).numpy()
        if (out_index + 1) % 100 == 0:
            print(f"  {out_index + 1}/{len(indices)} events", flush=True)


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
        encode_events(source, indices, destination, ae, device, args.encode_batch)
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
    parser.add_argument("--encode-batch", type=int, default=4, help="VIL frames per AE batch")
    parser.add_argument("--limit-events", type=int, help="Maximum eligible events per subset for a smoke test")
    parser.add_argument("--vil-missing-path", type=Path, default=PROJECT_ROOT / "assets/sevir/event_vil_missing.json")
    parser.add_argument("--vil-missing-threshold", type=float, default=1.0, help="Maximum VIL missing fraction; 1 keeps all events")
    args = parser.parse_args()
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
    ae = load_autoencoder(args.ae_ckpt, device)
    for event_type in event_types:
        encode_subset(args, event_type, quality, ae, device)


if __name__ == "__main__":
    main()
