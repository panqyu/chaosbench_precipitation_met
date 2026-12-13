"""Paired MeT and Looped-DiT evaluation on one stream of SEVIR windows."""

import json

from met_lfm.metrics import THRESHOLDS


def check_pair(met, looped):
    if met["model_args"].get("backbone", "met") != "met" or looped["model_args"].get("backbone") != "looped_dit":
        raise ValueError("Use MeT for --config and Looped-DiT for --compare-config.")
    for key, default in (("vae_checkpoint_path", None), ("latent_size", 48)):
        if met["model_args"].get(key, default) != looped["model_args"].get(key, default):
            raise ValueError(f"Different {key} in the two model configurations.")
    # Pixel evaluation ignores the training latent store and single-frame target length.
    defaults = dict(in_frames=13, zarr_root=None, event_timestamps_path=None, vil_missing_path=None,
                    latent_stats_path=None, vil_missing_threshold=0.05, event_type=["storm"],
                    date_train_before="2019-01-01", date_val_before="2019-06-01",
                    stride={}, variables=["vil"], vil_norm="linear")
    for key, default in defaults.items():
        a, b = (cfg["data_args"].get(key, default) for cfg in (met, looped))
        if key.startswith("date_"):
            a, b = str(a), str(b)
        if key == "event_type":
            a, b = ([v] if isinstance(v, str) else v for v in (a, b))
        if a != b:
            raise ValueError(f"Different data_args.{key}. Use the same SEVIR evaluation data.")


def _pair(a, b):
    return {"met": a, "looped_dit": b, "delta": None if a is None or b is None else b - a}


def _display(value):
    return "—" if value is None else f"{value:.5f}"


def write_comparison(directory, met, looped, protocol):
    """Report Looped-DiT minus MeT. Preserve undefined scores instead of imputing zeros."""
    metrics = {
        "CSI-M ↑": "csi_from_mean_m", "CSI-M (16×16) ↑": "csi_pool_from_mean_m",
        "POD ↑": "pod_from_mean_m", "FAR ↓": "far_from_mean_m", "HSS ↑": "hss_from_mean_m",
        "FSS ↑": "fss_m_from_mean", "MSE ↓": "mse_from_mean_mean", "CRPS ↓": "crps_mean",
    }
    by_lead = {
        "CSI-M": "csi_m_from_mean_lead_time", "CSI-M (16×16)": "csi_pool_m_from_mean_lead_time",
        "FSS": "fss_m_from_mean_lead_time", "MSE": "mse_from_mean_t_list", "CRPS": "crps_t_list",
    }
    summary = {label: _pair(met[key], looped[key]) for label, key in metrics.items()}
    leads = {
        minutes: {label: _pair(met[key][i], looped[key][i]) for label, key in by_lead.items()}
        for i, minutes in enumerate(protocol["lead_minutes"])
    }
    thresholds = {
        t: _pair(met["csi_from_mean_mean"][t], looped["csi_from_mean_mean"][t]) for t in THRESHOLDS
    }
    report = dict(protocol, use_ema=met["use_ema"], num_loops=looped["num_loops"],
                  met_checkpoint=met["checkpoint"], looped_checkpoint=looped["checkpoint"],
                  delta="looped_dit - met", summary=summary, by_lead_minutes=leads, csi_by_threshold=thresholds)
    (directory / "comparison.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )

    lines = [
        f"# SEVIR {protocol['split']} · MeT 与 Looped-DiT",
        "",
        f"共评估 {protocol['num_samples']} 个窗口，每个窗口输入 {protocol['in_frames']} 帧，"
        f"预报 {protocol['rollout']} 帧。每个模型使用 {protocol['members']} 个集合成员，"
        f"每帧 {protocol['steps']} 步 Euler，起始种子 {protocol['seed']}。"
        f"Looped-DiT 循环 {looped['num_loops']} 轮，两个模型均使用{' EMA' if met['use_ema'] else '原始'} 权重。",
        "",
        "差值为 Looped-DiT 减 MeT。↑ 越高越好，↓ 越低越好。— 表示分母为零，相关差值也留空。",
        "",
    ]

    if protocol["num_samples"] < protocol["num_available"]:
        lines[2:2] = [
            f"> **部分窗口**　只评估了按时间排序的前 {protocol['num_samples']} 个窗口，"
            f"该划分共 {protocol['num_available']} 个可用窗口。结果仅代表所选样本。",
            "",
        ]

    def table(title, rows):
        lines.extend([f"| {title} | MeT | Looped-DiT | 差值 |", "|---|---:|---:|---:|"])
        for label, values in rows.items():
            lines.append(f"| {label} | " + " | ".join(_display(x) for x in values.values()) + " |")
        lines.append("")

    table("总体指标", summary)
    table("VIL 阈值下的 CSI ↑", thresholds)
    for label in by_lead:
        table(f"{label} · 预报时效（分钟）", {m: row[label] for m, row in leads.items()})
    path = directory / "comparison.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved {path.resolve()}")
