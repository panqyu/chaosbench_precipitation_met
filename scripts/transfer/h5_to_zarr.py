"""Convert SEVIR VIL HDF5 files to the Zarr 2 layout used by MeT."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np
import zarr
from numcodecs import Blosc, VLenUTF8, blosc


EVENT_SHAPE = (384, 384, 49)
EVENT_TYPES = ("storm", "random")


def copy_batch(job):
    path, start, stop, output_path, offset = job
    # Each process owns whole event chunks and opens its own HDF5 handle.
    output = zarr.open_array(output_path, mode="r+")
    with h5py.File(path, "r") as source:
        output[offset + start:offset + stop] = source["vil"][start:stop]
    return stop - start


def convert_events(source_dir, destination, event_type, batch_size, limit_events, workers=1):
    pattern = f"*{event_type.upper()}EVENTS*.h5"
    files = sorted(source_dir.glob(f"*/{pattern}"))
    if not files:
        raise FileNotFoundError(f"No {event_type} VIL files matching vil/<year>/{pattern}")
    if destination.exists():
        raise FileExistsError(f"Output already exists: {destination}")

    sources = []
    event_ids = []
    total = 0
    for path in files:
        with h5py.File(path, "r") as source:
            pixels, ids = source["vil"], source["id"]
            if pixels.ndim != 4 or pixels.shape[1:] != EVENT_SHAPE or pixels.dtype != np.uint8:
                raise ValueError(f"Expected uint8 VIL with shape (N, {EVENT_SHAPE}) in {path}")
            if ids.shape != (len(pixels),) or h5py.check_string_dtype(ids.dtype) is None:
                raise ValueError(f"Expected one string ID per VIL event in {path}")
            count = len(pixels) if limit_events is None else min(len(pixels), limit_events - total)
            event_ids.extend(ids.asstr(encoding="utf-8")[:count])
        sources.append((path, count, total))
        total += count
        if total == limit_events:
            break
    if total == 0:
        raise ValueError(f"No {event_type} events found in {source_dir}")

    destination.parent.mkdir(parents=True, exist_ok=True)
    compressor = Blosc(cname="zstd", clevel=1, shuffle=Blosc.BITSHUFFLE)
    with TemporaryDirectory(prefix=f".{event_type}-", dir=destination.parent) as tmp:
        staged = Path(tmp) / "store"
        staged.mkdir()
        data_out = zarr.open_array(
            str(staged / "data.zarr"), mode="w", shape=(total, *EVENT_SHAPE),
            chunks=(1, *EVENT_SHAPE), dtype="uint8", compressor=compressor,
        )
        ids_out = zarr.open_array(
            str(staged / "ids.zarr"), mode="w", shape=(total,),
            chunks=(min(total, 1024),), dtype=object, object_codec=VLenUTF8(),
            compressor=compressor,
        )
        # ID chunks can span files. Only the parent writes them, in source order.
        ids_out[:] = np.asarray(event_ids, dtype=object)
        if workers == 1:
            for path, count, offset in sources:
                with h5py.File(path, "r") as source:
                    for start in range(0, count, batch_size):
                        stop = min(start + batch_size, count)
                        data_out[offset + start:offset + stop] = source["vil"][start:stop]
                print(f"{event_type}: {offset + count:,}/{total:,} events ({path.name})", flush=True)
        else:
            jobs = [
                (path, start, min(start + batch_size, count), str(staged / "data.zarr"), offset)
                for path, count, offset in sources
                for start in range(0, count, batch_size)
            ]
            with ProcessPoolExecutor(
                max_workers=min(workers, len(jobs)), mp_context=get_context("spawn"),
                initializer=blosc.set_nthreads, initargs=(2,),
            ) as pool:
                done = 0
                for i, size in enumerate(pool.map(copy_batch, jobs), 1):
                    done += size
                    if i % 32 == 0 or done == total:
                        print(f"{event_type}: {done:,}/{total:,} events", flush=True)
        if data_out.nchunks_initialized != total:
            raise RuntimeError(f"Incomplete VIL data in {staged}")
        if destination.exists():
            raise FileExistsError(f"Output already exists: {destination}")
        staged.rename(destination)
    print(f"Wrote {event_type}: {total:,} events to {destination}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path, help="Root containing vil/<year>/*.h5")
    parser.add_argument("--output-root", required=True, type=Path, help="Destination Zarr root")
    parser.add_argument("--event-types", nargs="+", choices=EVENT_TYPES, default=EVENT_TYPES)
    parser.add_argument("--batch-size", type=int, default=8, help="Events read per batch (default: 8)")
    parser.add_argument("--workers", type=int, default=1, help="Parallel HDF5 readers and Zarr writers")
    parser.add_argument("--limit-events", type=int, help="Maximum events per type for a smoke test")
    args = parser.parse_args()
    if args.workers < 1 or args.batch_size < 1 or (args.limit_events is not None and args.limit_events < 1):
        parser.error("--workers, --batch-size and --limit-events must be positive")

    source = args.data_root.resolve() / "vil"
    root = args.output_root.resolve() / "vil"
    if not source.is_dir():
        parser.error(f"VIL input directory does not exist: {source}")
    if root.is_relative_to(source):
        parser.error("The Zarr output must be outside the HDF5 VIL input directory")
    for event_type in dict.fromkeys(args.event_types):
        convert_events(source, root / event_type, event_type, args.batch_size, args.limit_events, args.workers)


if __name__ == "__main__":
    main()
