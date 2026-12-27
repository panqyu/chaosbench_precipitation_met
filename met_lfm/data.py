"""SEVIR VIL windows in pixel space or normalized FlowCast latent space."""

import json
from datetime import date
from math import isfinite
from pathlib import Path
from warnings import warn

import numpy as np
from torch.utils.data import Dataset

from met_lfm.config import rollout_schedule


def load_latent_stats(path):
    with Path(path).open(encoding="utf-8") as file:
        stats = json.load(file)
    mean, std = float(stats["latent_mean"]), float(stats["latent_std"])
    if not isfinite(mean) or not isfinite(std) or std <= 0:
        raise ValueError(f"Invalid FlowCast latent statistics in {path}")
    return mean, std


class SEVIRDataset(Dataset):
    """Read 49-frame event records and enumerate windows within a date split."""

    def __init__(self, data_args, split, *, latents, forecast_frames):
        import zarr

        if split not in ("train", "val", "test"):
            raise ValueError(f"Unknown split: {split}")
        if list(data_args.get("variables", ["vil"])) != ["vil"]:
            raise ValueError("This dataset supports only VIL")
        if data_args.get("vil_norm", "linear") != "linear":
            raise ValueError("The frozen FlowCast autoencoder requires vil_norm: linear")

        self.latents = latents
        self.in_frames = int(data_args.get("in_frames", 13))
        self.out_frames = int(data_args.get("out_frames", 12) if forecast_frames is None
                              else forecast_frames)
        self.window_size = self.in_frames + self.out_frames
        if self.in_frames < 1 or self.out_frames < 1 or self.window_size > 49:
            raise ValueError("A SEVIR window needs positive context and forecast lengths totaling at most 49")
        # Shorter histories can start later to keep the same forecast origins.
        start_offset = data_args.get("window_start_offset", 0)
        if type(start_offset) is not int or not 0 <= start_offset <= 49 - self.window_size:
            raise ValueError("window_start_offset must leave room for a complete SEVIR window")

        train_before = date.fromisoformat(str(data_args.get("date_train_before", "2019-01-01")))
        val_before = date.fromisoformat(str(data_args.get("date_val_before", "2019-06-01")))
        shared = data_args.get("share_val_test") is True
        if shared:
            if train_before != val_before:
                raise ValueError("share_val_test requires equal train and validation cutoffs")
            if split == "val":
                split = "test"
        elif train_before >= val_before:
            raise ValueError("date_train_before must precede date_val_before")

        with Path(data_args["event_timestamps_path"]).open(encoding="utf-8") as file:
            timestamps = json.load(file)
        threshold = float(data_args.get("vil_missing_threshold", 0.05))
        missing_map = {}
        # Shared validation must apply the same VIL quality filter as pixel evaluation.
        missing_path = data_args.get("vil_missing_path")
        if (not latents or (shared and split == "test")) and threshold < 1.0 and missing_path:
            with Path(missing_path).open(encoding="utf-8") as file:
                missing_map = json.load(file)
        if latents:
            self.mean, self.std = load_latent_stats(data_args["latent_stats_path"])

        event_types = data_args.get("event_type", ["storm"])
        if isinstance(event_types, str):
            event_types = [event_types]
        strides = data_args.get("stride", {})
        root = Path(data_args["zarr_root"])
        variable = data_args.get("latent_store", "vil_latent") if latents else "vil"
        event_shape = (49, 4, 48, 48) if latents else (384, 384, 49)
        self.arrays = {}
        events = []
        missing_timestamps = []
        for event_type in event_types:
            path = root / variable / event_type
            array = zarr.open(str(path / "data.zarr"), mode="r")
            ids = zarr.open(str(path / "ids.zarr"), mode="r")
            expected_shape = (ids.shape[0], *event_shape)
            if array.shape != expected_shape:
                raise ValueError(f"Unexpected data shape {array.shape} in {path}; expected "
                                 f"{expected_shape} based on the event IDs")
            self.arrays[event_type] = array
            event_timestamps = timestamps.get(event_type, {})
            ratios = missing_map.get(event_type, {})
            id_indices = {
                identifier.decode("utf-8") if isinstance(identifier, bytes) else identifier: index
                for index, identifier in enumerate(ids[:].tolist())
            }
            for event_id, index in sorted(id_indices.items()):
                if ratios:
                    if event_id not in ratios:
                        raise ValueError(f"Missing VIL quality entry for {event_type}/{event_id}")
                    if ratios[event_id] > threshold:
                        continue
                timestamp = event_timestamps.get(event_id)
                if timestamp is None:
                    missing_timestamps.append(f"{event_type}/{event_id}")
                    continue
                day = date.fromisoformat(timestamp[:10])
                event_split = "train" if day < train_before else "val" if day < val_before else "test"
                if event_split == split:
                    events.append((timestamp, event_type, event_id, index))

        if missing_timestamps:
            warn(f"Skipped {len(missing_timestamps)} SEVIR events without timestamps, "
                 f"including {', '.join(missing_timestamps[:3])}", stacklevel=2)

        events.sort(key=lambda event: event[0])
        self.windows = []
        for _, event_type, event_id, index in events:
            stride = int(strides.get(event_type, 12))
            if stride < 1:
                raise ValueError(f"Stride for {event_type} must be positive")
            self.windows.extend(
                (event_type, event_id, index, start)
                for start in range(start_offset, 50 - self.window_size, stride)
            )
        self.num_events = len(events)

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, index):
        event_type, _, event_index, start = self.windows[index]
        array = self.arrays[event_type]
        frames = slice(start, start + self.window_size)
        if self.latents:
            window = array[event_index, frames].astype(np.float32, copy=False)
            window = (window - self.mean) / self.std
        else:
            window = array[event_index, :, :, frames].astype(np.float32)
            window[window == 255] = 0
            window = (window.transpose(2, 0, 1)[:, None] / 255.0)
        return window[:self.in_frames], window[self.in_frames:]


def build_train_dataset(config):
    # A common window keeps all sampled leads available, including the longest.
    args = config["model_args"]
    if args.get("persistent_memory"):
        data = config["data_args"]
        # W3S6 uses the same loss window on both splits. The original persistent run uses 12 leads.
        frames = None if "supervised_steps" in data else 12
        return build_dataset(data, "train", latents=True, forecast_frames=frames)
    steps, _ = rollout_schedule(args)
    frames = steps[-1] if steps else (2 if float(args.get("rollout_weight", 0)) > 0 else None)
    return build_dataset(config["data_args"], "train", latents=True, forecast_frames=frames)


def build_dataset(data_args, split, *, latents: bool, forecast_frames=None):
    # Only the default latent loss windows use warmup. Explicit forecast requests keep IN6.
    if (latents and forecast_frames is None and "supervised_steps" in data_args
            and (split in ("train", "val") or data_args.get("share_val_test") is True)):
        history = data_args["memory_warmup_steps"] + 1
        offset = data_args.get("window_start_offset", 0) + data_args["in_frames"] - history
        data_args = dict(data_args, in_frames=history, window_start_offset=offset)
        forecast_frames = data_args["supervised_steps"]
    return SEVIRDataset(data_args, split, latents=latents, forecast_frames=forecast_frames)
