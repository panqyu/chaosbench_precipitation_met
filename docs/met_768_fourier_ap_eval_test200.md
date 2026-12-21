# MeT-768 Fourier AP 停训评估单｜SEVIR Test 前 200 个事件

> **给管理员**　请在原 H20 环境提交 **1 个单卡评估作业**，先对比原始 MeT E150 和 Fourier AP E28，再串行评估 E5、E10、E15、E20、E25。与已有 FlowCast 和 FCDMv21-L 对齐，全程使用 `--split test`、`eval_args.limit_events: 200`，共 **804 个窗口**。请先回传作业号和日志位置，完成后发回中文对比表与各组 `metrics.json`。**只做评估，保持训练暂停，无需等到第 50 轮。**

[停训记录](https://github.com/panqyu/chaosbench_precipitation_met/tree/met-ap-progress)显示，2026-12-15 18:03 已完成第 28 轮，共 3,556 次更新，EMA 单步验证损失最低值为 0.263246596。本次用[原作业的评估代码](https://github.com/panqyu/chaosbench_precipitation_met/blob/fb56cca8ab2205086b0032100295a8dad674d46b/eval.py)检查未来一小时的滚动预报效果。**主对比固定为基线 E150 和按验证损失选出的 AP E28**。其他轮次展示微调过程，不根据测试集重新选点。

| 顺序 | 权重 | 取自本次 AP 作业目录 |
|---|---|---|
| 1 | 微调前基线 E150 | 根目录 `source.ckpt`，沿用微调时封存的 EMA |
| 2 | AP E28 | `formal_ap_4gpu/checkpoints/best.ckpt`，同轮的 `last.ckpt` 仅作备用，E28 只评一次 |
| 3–7 | AP E5、E10、E15、E20、E25 | 同一 checkpoints 目录的 `epoch_005.ckpt` 至 `epoch_025.ckpt`，每 5 轮一份 |

## 历史对照

沿用项目已有的 4 成员测试子集。下表数值来自历史评估，本作业只运行 MeT。对照表中的 CSI-M、16×16 池化 CSI-M 和 FSS-M 采用集合均值，CRPS 为原始 VIL 量纲的高斯近似。

| 模型 | 对照记录 | CSI-M ↑ | 池化 CSI-M ↑ | FSS-M ↑ | CRPS ↓ |
|---|---|---:|---:|---:|---:|
| FlowCast | `flowcast_vil/20260810_153651` | 0.46976 | 0.54480 | 0.69516 | 5.07933 |
| FCDMv21-L 无辅助损失 | `20261106_215635` | 0.44018 | 0.49259 | 0.64972 | 5.08840 |
| FCDMv21-L Fourier AP | `20261106_203115` | 0.44292 | 0.50243 | 0.65540 | 5.10404 |

来源为原 nowcasting 仓库的 `eval_flowcast/outputs/flowcast_vil/20260810_153651/metrics.json` 和 `eval_lfm/ablation_lfm_l_noot_aux_20261107.md`。两组 FCDMv21-L 均为 LFM、关闭 OT 和 CFG。FlowCast 与 FCDMv21-L 整段生成 12 帧，MeT 逐帧滚动，10 步 Euler 的计算量不同。

## 提交前确认

- 根据原作业记录确认 `SEVIR_BASE` 和 `AP_RUN` 的绝对路径并导出，后者通常为 `$SEVIR_BASE/result/runs/met_768_ap50_XXXXXXXX`。若有多个候选，核对 `formal_ap_4gpu/events.jsonl` 的轮次、步数和损失。只使用本次可信的作业目录。进度分支用于核对，推理使用原作业保存的 `code/` 和 `formal_ap_4gpu.local.yaml`。
- 在调度器中申请一张 H20，将下方完整 Bash 块作为作业主体，传入上述两个变量，沿用调度器分配的可见设备。代码和断点只读，结果写入新的独立目录。
- 固定 `test`、原始 VIL、13 帧输入、12 帧自由滚动、每帧 10 步 Euler、4 个 EMA 集合成员、batch size 1、起始种子 42。保留训练配置的 `out_frames: 1`。`limit_events` 写入 YAML，保留按时间排序的前 200 个有效事件的全部窗口，不传 `--limit-samples`。
- 测试集从 2019-06-01 起，VIL 缺失率上限为 1%。步幅为 `storm: 4`、`random: 12`。本次覆盖 2019-06-01 至 06-11 UTC，共 51 个 storm 和 149 个 random，合计 `51 × 7 + 149 × 3 = 804` 个窗口。

## 作业脚本

```bash
set -euo pipefail
source "$SEVIR_BASE/env/met-sevir/bin/activate"
AP_RUN=$(realpath "$AP_RUN")
export AP_RUN PYTHONDONTWRITEBYTECODE=1
cd "$AP_RUN/code"
export PYTHONPATH="$PWD"
sha256sum -c "$AP_RUN/code.sha256"
sha256sum -c "$AP_RUN/source.sha256"
OUT=$(mktemp -d "$AP_RUN/eval_ap_test200_XXXXXXXX")
export OUT
echo "评估目录 $OUT"

python -u - <<'PY' 2>&1 | tee "$OUT/job.log"
import hashlib, json, os, subprocess, sys
from collections import Counter
from pathlib import Path
import torch, yaml
from met_lfm.config import load_config
from met_lfm.data import build_dataset

run, out = Path(os.environ["AP_RUN"]), Path(os.environ["OUT"])
train = run / "formal_ap_4gpu"
ck = train / "checkpoints"
cfg = load_config(run / "formal_ap_4gpu.local.yaml")
if torch.cuda.device_count() != 1:
    raise SystemExit("请在只分配一张可见 GPU 的作业中运行。")
epochs = [x for x in map(json.loads, (train / "events.jsonl").read_text().splitlines())
          if x.get("event") == "epoch"]
end = epochs[-1]
if (end["epoch"], end["global_step"]) != (28, 3556) or abs(end["val_loss"] - 0.263246596) > 1e-7:
    raise SystemExit("停训记录不符，请核对 AP_RUN。")
print("GPU", torch.cuda.get_device_name(0), "AP", cfg["model_args"]["fourier_ap_weight"],
      "LR", cfg["model_args"]["learning_rate"])

protocol = dict(split="test", limit_events=200, use_ema=True, rollout=12,
                steps=10, members=4, batch_size=1, seed=42)
cfg["eval_args"].update(protocol, device="cuda", output_dir=str(out))
config = out / "eval_test200.local.yaml"
config.write_text(yaml.safe_dump(cfg, sort_keys=False))
ds = build_dataset(cfg["data_args"], "test", latents=False, forecast_frames=12)
events = {}
windows = []
for kind, uid, _, start in ds.windows:
    key = (kind, uid)
    if key not in events and len(events) == protocol["limit_events"]:
        break
    events[key] = None
    windows.append((kind, uid, start))
count = len(windows)
raw = "".join(f"{k}\t{i}\t{s}\n" for k, i, s in windows).encode("utf-8")
digest = hashlib.sha256(raw).hexdigest()
print("事件", Counter(k for k, _ in events), "窗口", count, "全部测试窗口", len(ds), "SHA-256", digest)
(out / "windows.tsv").write_bytes(raw)
(out / "events.json").write_text(json.dumps(list(events), indent=2))
if (len(events), count, len(ds)) != (200, 804, 14763) or digest != (
        "402f0442bc1aa78ceed09435216799b1cdc616a24c677176994e69c61eb1b80a"):
    raise SystemExit("与 FlowCast 测试窗口不一致，请核对数据版本、划分、排序、缺失率和步幅。")
protocol.update(num_samples=count, num_available=len(ds), in_frames=13,
                lead_minutes=list(range(5, 61, 5)), crps_method="gaussian",
                thresholds=[16, 74, 133, 160, 181, 219], pool_size=16, fss_scales=[1, 4, 16])
del ds

def verify(path, epoch):
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if (state["h20"]["epoch"], state["global_step"]) != (epoch, epoch * 127):
        raise ValueError(f"权重轮次或更新数不符 {path}")
    if not any(k.startswith("ema.") for k in state["state_dict"]):
        raise ValueError(f"权重缺少 EMA {path}")

final = ck / "best.ckpt"
if not final.is_file():
    final = ck / "last.ckpt"
jobs = [("baseline_E150", run / "source.ckpt", 150), ("AP_E28", final, 28)]
for e in (5, 10, 15, 20, 25):
    path = ck / f"epoch_{e:03d}.ckpt"
    if path.is_file():
        jobs.append((f"AP_E{e}", path, e))
    else:
        print("缺少中间快照，跳过并报告", path)

for _, path, epoch in jobs:
    verify(path, epoch)
print("预计评估", len(jobs), "份权重")
scores = {}
for name, path, _ in jobs:
    dest = out / name
    print("开始评估", name, path)
    subprocess.run([sys.executable, "-u", "eval.py", "--config", str(config),
                    "--checkpoint", str(path), "--split", "test", "--device", "cuda",
                    "--output-dir", str(dest)], check=True)
    result = json.loads((dest / "metrics.json").read_text())
    for key, value in protocol.items():
        if result.get(key) != value:
            raise ValueError(f"{name} 的 {key} 不符，实测 {result.get(key)}，预期 {value}")
    scores[name] = result

def show(x):
    return "—" if x is None else f"{x:.6f}"

lines = [f"# SEVIR Test 前 200 个事件｜{count} 个窗口",
         "", "主对比采用验证集选定的 E28。其余 AP 轮次用于观察微调过程。", "",
         "| 模型 | CSI-M ↑ | 池化 CSI-M ↑ | FSS-M ↑ | CRPS ↓ |",
         "|---|---:|---:|---:|---:|",
         "| FlowCast（历史） | 0.46976 | 0.54480 | 0.69516 | 5.07933 |",
         "| FCDMv21-L 无辅助损失（历史） | 0.44018 | 0.49259 | 0.64972 | 5.08840 |",
         "| FCDMv21-L Fourier AP（历史） | 0.44292 | 0.50243 | 0.65540 | 5.10404 |"]
for name in ("baseline_E150", "AP_E28"):
    keys = ("csi_from_mean_m", "csi_pool_from_mean_m", "fss_m_from_mean", "crps_mean")
    lines.append("| " + name + " | " + " | ".join(show(scores[name][k]) for k in keys) + " |")
lines.extend(["", "下表括号内为各轮次减去 E150 的差值。— 表示该项无定义。", ""])
def table(title, rows):
    lines.extend(["| " + title + " | " + " | ".join(scores) + " |",
                  "|---|" + "---:|" * len(scores)])
    for label, values in rows:
        base = values[0]
        cells = [show(base)] + [show(x) if x is None or base is None
                 else f"{show(x)} ({x-base:+.6f})" for x in values[1:]]
        lines.append("| " + label + " | " + " | ".join(cells) + " |")
    lines.append("")

overall = {"CSI-M ↑": "csi_from_mean_m", "CSI-M 16×16 ↑": "csi_pool_from_mean_m",
           "FSS ↑": "fss_m_from_mean", "CRPS ↓": "crps_mean", "CRPS/255 ↓": "crps_mean_scaled"}
table("全时效", [(label, [r[k] for r in scores.values()]) for label, k in overall.items()])
table("CSI 阈值 ↑", [(str(t), [r["csi_from_mean_mean"][str(t)] for r in scores.values()])
                    for t in (16, 74, 133, 160, 181, 219)])
for label, key in [("CSI-M ↑", "csi_m_from_mean_lead_time"),
                   ("池化 CSI-M ↑", "csi_pool_m_from_mean_lead_time"),
                   ("FSS ↑", "fss_m_from_mean_lead_time"), ("CRPS ↓", "crps_t_list")]:
    table(label, [(f"+{m} min", [r[key][i] for r in scores.values()])
                  for i, m in enumerate(protocol["lead_minutes"])])
(out / "comparison.md").write_text("\n".join(lines), encoding="utf-8")
print("评估完成", out / "comparison.md")
PY
```

## 验收与回传

1. **提交后**回传作业号、节点、GPU 和调度日志位置。运行后补充 `OUT` 绝对路径与 `job.log`，确认 E150、E28 使用同一批窗口。
2. **核对样本**。确认每份 `metrics.json` 的 `split=test`、`limit_events=200`、`num_samples=804`、`num_available=14763`。脚本会对照原 MeT 与 FlowCast 的窗口清单，按事件类型、ID、起始帧和顺序校验 SHA-256。若不一致，请排查数据和配置，禁止用 `--limit-samples 804` 截断替代。
3. **完成后**回传 `comparison.md`、各组 `metrics.json`、`windows.tsv`、`events.json`、缺失快照及耗时。中文总结先对比 E28、E150 与历史 FlowCast、FCDMv21-L 的全时效指标，再说明 E28 相对 E150 在 +5、+30、+60 分钟的变化。高阈值未定义时保留空值，结论限于本次测试子集。
4. **若中断**，保留已完成结果和报错日志，报告失败的权重、报错信息和未完成清单。不要恢复训练或覆盖旧权重。
