"""Check the full, unfiltered H20 conversion and prepare a Linux MeT config."""

import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import yaml
import zarr

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from met_lfm.config import load_config
from met_lfm.data import build_dataset


def check_subset(raw, root, event_type, limit, timestamps, preflight=False):
    if not preflight:
        pixels = zarr.open_array(str(root / "vil" / event_type / "data.zarr"), mode="r")
        latents = zarr.open_array(str(root / "vil_latent" / event_type / "data.zarr"), mode="r")
    expected = []
    for path in sorted((raw / "vil").glob(f"*/*{event_type.upper()}EVENTS*.h5")):
        with h5py.File(path, "r") as source:
            start = len(expected)
            n = len(source["id"]) if limit is None else min(len(source["id"]), limit - start)
            if n:
                expected.extend(source["id"].asstr()[:n])
            if n and not preflight:
                np.testing.assert_array_equal(pixels[start], source["vil"][0], err_msg=str(path))
                if not np.isfinite(latents[start]).all():
                    raise ValueError(f"Non-finite latent at {event_type}/{start}")
        if len(expected) == limit:
            break
    if not expected or (limit is not None and len(expected) != limit):
        raise ValueError(f"Insufficient HDF5 input for {event_type}")
    if limit is None and set(expected) != set(timestamps[event_type]):
        raise ValueError(f"{event_type} HDF5 IDs do not match the bundled SEVIR timestamps")
    if preflight:
        print(f"{event_type}: {len(expected):,} HDF5 rows, IDs match timestamp metadata")
        return
    for name, array, shape, dtype in (
        ("vil", pixels, (384, 384, 49), np.uint8),
        ("vil_latent", latents, (49, 4, 48, 48), np.float32),
    ):
        ids = zarr.open_array(str(root / name / event_type / "ids.zarr"), mode="r")
        actual = [x.decode() if isinstance(x, bytes) else x for x in ids[:].tolist()]
        if actual != expected:
            raise ValueError(f"Wrong ID count or order in {name}/{event_type}")
        if array.shape != (len(expected), *shape) or array.dtype != dtype:
            raise ValueError(f"Unexpected {name}/{event_type} shape or dtype: {array}")
        if array.nchunks_initialized != array.nchunks:
            raise ValueError(f"Missing chunks in {name}/{event_type}")
    print(f"{event_type}: {len(expected):,} rows, {len(set(expected)):,} unique IDs, checks passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--zarr-root", type=Path, required=True)
    parser.add_argument("--limit-events", type=int, help="Check a storm-only smoke run")
    parser.add_argument("--preflight", action="store_true", help="Check input coverage before conversion")
    args = parser.parse_args()
    base = args.base.resolve()
    root = args.zarr_root.resolve()
    config = load_config(PROJECT_ROOT / "configs/met_sevir.yaml")
    data = config["data_args"]
    data.update(zarr_root=str(root), latent_store="vil_latent")
    timestamps = json.loads(Path(data["event_timestamps_path"]).read_text(encoding="utf-8"))
    for event_type in (["storm"] if args.limit_events else data["event_type"]):
        check_subset(base / "data/sevir-data", root, event_type, args.limit_events, timestamps, args.preflight)
    if args.limit_events or args.preflight:
        return

    for split in ("train", "val", "test"):
        dataset = build_dataset(data, split, latents=split != "test",
                                forecast_frames=12 if split == "test" else 1)
        if not len(dataset) or not all(np.isfinite(x).all() for x in dataset[0]):
            raise ValueError(f"Empty split or invalid first sample: {split}")
        print(f"{split}: {dataset.num_events:,} events, {len(dataset):,} windows")

    for name in ("met_sevir", "met_sevir_768"):
        template = load_config(PROJECT_ROOT / "configs" / f"{name}.yaml")
        template["data_args"].update(zarr_root=str(root), latent_store="vil_latent")
        if template["data_args"] != data:
            raise ValueError(f"Unverified data settings in {name}")
        template["model_args"]["vae_checkpoint_path"] = str(base / "model/flowcast/ae_early_stopping_model.pt")
        template["train_args"]["output_dir"] = str(base / "result/runs" / name)
        template["eval_args"]["output_dir"] = str(base / "result/outputs" / name)
        out = base / "result/configs" / f"{name}_h20.yaml"
        out.parent.mkdir(parents=True, exist_ok=True)
        content = yaml.safe_dump(template, sort_keys=False)
        if out.exists():
            if out.read_text(encoding="utf-8") != content:
                raise FileExistsError(f"Existing config differs, left unchanged: {out}")
        else:
            out.write_text(content, encoding="utf-8")
        print(f"Verified server config: {out}")


if __name__ == "__main__":
    main()
