"""Print a Markdown comparison for matching, independently evaluated SEVIR runs."""

import argparse
import json
from pathlib import Path


def comparison(paths):
    protocol = None
    ensemble = None
    rows = []
    for path in paths:
        scores = json.loads(path.read_text(encoding="utf-8"))
        if scores.get("include_val_test_in_train"):
            raise ValueError(f"Cannot compare an exposed run: {path}")
        keys = ("split", "in_frames", "lead_minutes", "thresholds", "pool_size", "fss_scales",
                "num_samples", "window_digest")
        if not scores.get("window_digest"):
            raise ValueError(f"Re-evaluate {path} with the current eval.py to identify the windows.")
        current = {key: scores[key] for key in keys}
        if protocol is not None and protocol != current:
            differences = [k for k in keys if protocol[k] != current[k]]
            raise ValueError(f"Different protocol in {path}: {differences}")
        protocol = current
        if scores["members"] > 1:
            settings = tuple(scores[k] for k in ("members", "steps", "seed", "batch_size", "crps_method"))
            if ensemble is not None and settings != ensemble:
                raise ValueError(f"Different ensemble settings in {path}")
            ensemble = settings
        crps = scores["crps_mean"] if scores["members"] > 1 else None
        values = (scores["csi_from_mean_m"], scores["csi_pool_from_mean_m"],
                  scores["csi_from_mean_mean"]["181"], scores["csi_from_mean_mean"]["219"],
                  scores["fss_m_from_mean"], scores["mse_from_mean_mean"], crps)
        label = scores["backbone"]
        if scores.get("persistent_memory"):
            label += " (persistent)"
        row = [label, str(scores["members"]), *("—" if v is None else f"{v:.4f}" for v in values)]
        rows.append("| " + " | ".join(row) + " |")
    return "\n".join([
        f"SEVIR {protocol['split']} · {protocol['num_samples']} 个窗口 · "
        f"{protocol['in_frames']}→{len(protocol['lead_minutes'])}", "",
        "| 模型 | 成员 | CSI-M ↑ | CSI-M (16) ↑ | CSI-181 ↑ | CSI-219 ↑ | FSS ↑ | MSE ↓ | CRPS ↓ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
    ])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metrics", nargs="+", type=Path)
    print(comparison(parser.parse_args().metrics))
