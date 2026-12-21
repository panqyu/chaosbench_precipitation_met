"""Paired evaluation on one stream of SEVIR windows."""

import json

from met_lfm.metrics import THRESHOLDS


def check_pair(met, looped):
    if met["data_args"].get("include_val_test_in_train"):
        raise ValueError("The first model must be an unexposed baseline.")
    if looped["data_args"].get("include_val_test_in_train") is True:
        if (met["model_args"].get("backbone") != "looped_dit"
                or met["model_args"] != looped["model_args"]
                or dict(met["data_args"], include_val_test_in_train=True) != looped["data_args"]):
            raise ValueError("Exposure control requires identical Looped-DiT model and data settings.")
        return
    if looped["model_args"].get("backbone", "met") == "met":
        first = met["model_args"].copy()
        second = looped["model_args"].copy()
        if (first.get("backbone", "met") != "met" or first.pop("c2ot_weight", 0)
                or not second.pop("c2ot_weight", 0) > 0 or first != second
                or met["data_args"] != looped["data_args"]):
            raise ValueError("MeT comparison requires identical model and data settings except for C²OT.")
        return
    if met["model_args"].get("backbone", "met") != "met" or looped["model_args"].get("backbone") != "looped_dit":
        raise ValueError("Use MeT for --config and Looped-DiT for --compare-config.")
    for key, default in (("vae_checkpoint_path", None), ("latent_size", 48)):
        if met["model_args"].get(key, default) != looped["model_args"].get(key, default):
            raise ValueError(f"Different {key} in the two model configurations.")
    # Models may generate different block lengths for the same forecast horizon.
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


def _display(value):
    return "—" if value is None else f"{value:.5f}"


def write_comparison(directory, first, second, protocol):
    """Report second minus first, leaving differences of undefined scores blank."""
    exposure = second.get("include_val_test_in_train", False)
    c2ot = second.get("c2ot_weight", 0)
    if c2ot:
        left, right = "baseline", "c2ot"
        a_label, b_label = "独立配对", "C²OT"
    elif exposure:
        left, right = "baseline", "exposed"
        a_label, b_label = "基线", "暴露组"
    else:
        left, right = "met", "looped_dit"
        a_label, b_label = "MeT", "Looped-DiT"

    def pair(a, b):
        return {left: a, right: b, "delta": None if a is None or b is None else b - a}

    metrics = {
        "CSI-M ↑": "csi_from_mean_m", "CSI-M (16×16) ↑": "csi_pool_from_mean_m",
        "POD ↑": "pod_from_mean_m", "FAR ↓": "far_from_mean_m", "HSS ↑": "hss_from_mean_m",
        "FSS ↑": "fss_m_from_mean", "MSE ↓": "mse_from_mean_mean", "CRPS ↓": "crps_mean",
    }
    by_lead = {
        "CSI-M": "csi_m_from_mean_lead_time", "CSI-M (16×16)": "csi_pool_m_from_mean_lead_time",
        "FSS": "fss_m_from_mean_lead_time", "MSE": "mse_from_mean_t_list", "CRPS": "crps_t_list",
    }
    summary = {label: pair(first[key], second[key]) for label, key in metrics.items()}
    leads = {
        minutes: {label: pair(first[key][i], second[key][i]) for label, key in by_lead.items()}
        for i, minutes in enumerate(protocol["lead_minutes"])
    }
    thresholds = {
        t: pair(first["csi_from_mean_mean"][t], second["csi_from_mean_mean"][t]) for t in THRESHOLDS
    }
    report = dict(protocol, use_ema=first["use_ema"],
                  delta=f"{right} - {left}", summary=summary, by_lead_minutes=leads, csi_by_threshold=thresholds)
    if c2ot:
        report["c2ot_weight"] = c2ot
    else:
        report["num_loops"] = second["num_loops"]
    # Preserve the original MeT comparison's checkpoint and frame keys.
    for key, result in ((left, first), ("looped" if right == "looped_dit" else right, second)):
        report[f"{key}_checkpoint"] = result["checkpoint"]
        report[f"{key}_out_frames"] = result["out_frames"]
        if exposure:
            report[f"{key}_epoch"] = result["epoch"]
            report[f"{key}_global_step"] = result["global_step"]
    (directory / "comparison.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )

    if c2ot:
        title = "MeT 独立配对与 C²OT"
        block_info = f"两组均逐帧生成，C²OT 条件权重为 {c2ot:g}。"
    else:
        title = "Looped-DiT 基线与暴露组" if exposure else "MeT 与 Looped-DiT"
        block_info = (f"两组均一次生成 {first['out_frames']} 帧。" if exposure else
                      f"MeT 每次生成 {first['out_frames']} 帧，Looped-DiT 每次生成 {second['out_frames']} 帧。")
        block_info += f"Looped-DiT 循环 {second['num_loops']} 轮，"
    delta = f"{b_label}减{a_label}"
    lines = [
        f"# SEVIR {protocol['split']} · {title}",
        "",
        f"共评估 {protocol['num_samples']} 个窗口，每个窗口输入 {protocol['in_frames']} 帧，"
        f"预报 {protocol['rollout']} 帧。每个模型使用 {protocol['members']} 个集合成员，"
        f"每次积分使用 {protocol['steps']} 步 Euler，起始种子 {protocol['seed']}。"
        f"{block_info}"
        f"两个模型均使用{' EMA' if first['use_ema'] else '原始'} 权重。",
        "",
        f"差值为{delta}。↑ 越高越好，↓ 越低越好。— 表示分母为零，相关差值也留空。",
        "",
    ]

    if exposure:
        lines[2:2] = [
            f"> **数据泄漏对照**　基线仅用 train，选用 epoch {first['epoch']}（{first['global_step']} 步）。"
            f"暴露组使用 train + val + test，选用 epoch {second['epoch']}（{second['global_step']} 步）。"
            "epoch 从 0 开始。暴露组得分仅用于衡量样本暴露的影响，不能作为泛化成绩。",
            "",
        ]

    if protocol["num_samples"] < protocol["num_available"]:
        lines[2:2] = [
            f"> **部分窗口**　只评估了按时间排序的前 {protocol['num_samples']} 个窗口，"
            f"该划分共 {protocol['num_available']} 个可用窗口。结果仅代表所选样本。",
            "",
        ]

    def table(title, rows):
        lines.extend([f"| {title} | {a_label} | {b_label} | 差值 |", "|---|---:|---:|---:|"])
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
