"""YAML configuration shared by training and evaluation."""

import math
from pathlib import Path

import yaml


PATH_KEYS = {
    "model_args": ("vae_checkpoint_path",),
    "data_args": ("zarr_root", "event_timestamps_path",
                  "vil_missing_path", "latent_stats_path"),
    "train_args": ("output_dir", "warm_start_checkpoint", "resume_from_checkpoint"),
    "eval_args": ("output_dir",),
}


def rollout_schedule(model_args):
    """The stochastic MeT experiment supervises just the last sampled lead."""
    mode = model_args.get("rollout_mode")
    if mode is None and "rollout_steps" not in model_args and "rollout_probs" not in model_args:
        return (), ()
    if mode != "stochastic":
        raise ValueError("Set rollout_mode: stochastic to sample rollout_steps.")
    if (model_args.get("backbone", "met") != "met" or model_args.get("fourier_ap_weight", 0)
            or model_args.get("rollout_weight", 0) or model_args.get("deep_supervision", False)
            or model_args.get("rollout_supervision", "final_only") != "final_only"
            or model_args.get("rollout_stop_gradient", True) is not True):
        raise ValueError("Stochastic rollout requires MeT, stop-gradient and final-only FM without auxiliaries.")
    steps = tuple(model_args.get("rollout_steps", ()))
    probs = tuple(model_args.get("rollout_probs", ()))
    if (not steps or len(steps) != len(probs) or any(type(k) is not int or k < 1 for k in steps)
            or tuple(sorted(set(steps))) != steps or any(not math.isfinite(p) or p <= 0 for p in probs)
            or not math.isclose(sum(probs), 1.0, abs_tol=1e-8)):
        raise ValueError("Expected increasing positive rollout_steps and matching positive rollout_probs summing to 1.")
    return steps, probs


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
