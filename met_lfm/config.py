"""YAML configuration shared by training and evaluation."""

from pathlib import Path

import yaml


PATH_KEYS = {
    "model_args": ("vae_checkpoint_path",),
    "data_args": ("zarr_root", "event_timestamps_path",
                  "vil_missing_path", "latent_stats_path"),
    "train_args": ("output_dir",),
    "eval_args": ("output_dir",),
}


def load_config(path):
    """Resolve configured asset paths relative to the YAML file."""
    path = Path(path).expanduser().resolve()
    with path.open(encoding="utf-8-sig") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        raise ValueError("Expected a YAML mapping.")
    for section, keys in PATH_KEYS.items():
        if section not in config:
            if section in {"model_args", "data_args"}:
                raise ValueError(f"Missing configuration section: {section}")
            config[section] = {}
        values = config[section]
        if not isinstance(values, dict):
            raise ValueError(f"Expected a mapping for {section}.")
        for key in keys:
            if values.get(key):
                item = Path(values[key]).expanduser()
                values[key] = str((path.parent / item).resolve())
    return config
