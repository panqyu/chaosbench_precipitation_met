# H20 训练提交单 · 双尺度 Deterministic Swin-MeT W3S12 + Log PSD

请提交 **一组单机 4 卡 H20 微调**。先完成 2 次优化器更新的短测，检查通过后脚本会从同一份原始权重启动正式训练。保留现有任务和数据，资源不足时排队。请回传作业号、代码版本、运行目录、短测指标、峰值显存及首轮耗时。训练结束后按第 5 节评估。

| 项目 | 设置 |
|---|---|
| 代码 | [GitHub 分支 codex/det-swin-met-log-psd](https://github.com/panqyu/chaosbench_precipitation_met/tree/codex/det-swin-met-log-psd)，训练代码提交 178d9008f167b6abcb25e3299226458561f09bc7 |
| 源权重 | H100 双尺度模型第 161 轮，文件 160-24150-0.04845.ckpt，内部 epoch=160、global_step=24150，794206080 字节 |
| 模型 | 48²×128 → 24²×512 → 48²×128，49,612,420 个可训练参数。在线网络与 EMA 均加载源 EMA，重置优化器和轮次 |
| 输入与监督 | SEVIR VIL 标准化 latent。首窗用索引 9–11 预热，以 12–23 的真值逐帧预测 13–24。训练期间不做 rollout 微调 |
| 目标 | 完整下一帧 latent 的 MSE + 0.005 × Log PSD。对每个样本、时次和通道做 FP32 正交二维 FFT，按半径向下取整，取 0–23 环的平均功率（含直流），各环加 0.01 后取自然对数，再对预测与真值的差平方取平均 |
| 训练 | 全参数 AdamW，学习率 1e-5，权重衰减 0.01，EMA 0.999，DropPath 0.2，梯度裁剪 1.0，种子 42，BF16，20 轮。按 EMA 单步 MSE 即 val_loss 最小选点，另记 val_log_psd |
| 资源 | 单节点 4 卡，每卡 11 窗口，累积 9 个微批，完整更新 396 窗口。每轮约 150 次更新，20 轮约 3000 步。建议 24 CPU、128 GiB 主存，另留至少 10 GiB 存储 |

## 1. 获取权重

本次交接需要本文件和单独传输的 checkpoint。GitHub 只含代码。使用已下载的本地文件，通过集群允许的渠道传到 H20 的可读目录，将绝对路径设为 SOURCE。**不要代换成随训练更新的 last.ckpt 或 last-v1.ckpt**。SHA-256 以第 2 节为准。

以下为已配置 H100 SSH 别名的 Windows 端复现命令，在本地 MET 根目录运行。已收到文件可跳过。H100 的最佳快照会轮换，若编号文件已被清理，请直接使用交接的本地副本。

```powershell
$dir = 'checkpoints/det_swin_met_w3s12_h100_2gpu'
New-Item -ItemType Directory -Force -Path $dir | Out-Null
$file = Join-Path $dir '160-24150-0.04845.ckpt'
if (-not (Test-Path -LiteralPath $file)) {
    scp -o StrictHostKeyChecking=yes 'chaosbench-server:/workspace/share/code/precipitation/chaosbench_precipitation_met/runs/det_swin_met_w3s12_h100_2gpu/checkpoints/160-24150-0.04845.ckpt' "$file.part"
    if ($LASTEXITCODE -ne 0) { throw 'Download failed' }
    if ((Get-FileHash "$file.part" -Algorithm SHA256).Hash -ne 'fc69469d22b2ae1e972bf06480e2b73a6177e28808815c02e3116778157f922b') { throw 'SHA-256 mismatch' }
    Move-Item -LiteralPath "$file.part" -Destination $file
}
Get-FileHash -LiteralPath $file -Algorithm SHA256
```

## 2. 在 H20 准备独立工作目录

在可写目录内运行 Bash。沿用已有 SEVIR 部署，先导出 SEVIR_BASE 和 SOURCE 两个绝对路径。默认目录结构见仓库 docs/h20_sevir.md。以下步骤在同一终端依次执行。运行目录需在计算节点可见。

```bash
set -euo pipefail
BASE=$(realpath "${SEVIR_BASE:?请先导出已有 SEVIR_BASE}")
SOURCE=$(realpath "${SOURCE:?请先导出第161轮权重的绝对路径}")
export BASE SOURCE
expected=fc69469d22b2ae1e972bf06480e2b73a6177e28808815c02e3116778157f922b
printf '%s  %s\n' "$expected" "$SOURCE" | sha256sum -c -
BRANCH=codex/det-swin-met-log-psd
checkout="met-psd-$(date +%Y%m%d-%H%M%S)"
git clone --single-branch --branch "$BRANCH" https://github.com/panqyu/chaosbench_precipitation_met.git "$checkout"
cd "$checkout"
export REPO="$PWD"
git merge-base --is-ancestor 178d9008f167b6abcb25e3299226458561f09bc7 HEAD
mkdir -p "$BASE/result/runs"
RUN=$(mktemp -d "$BASE/result/runs/det_psd_e161_XXXXXXXX")
export RUN
printf '%s\n' "$RUN"
printf '%s\n' "$BASE" > "$RUN/base.txt"
printf '%s\n' "$REPO" > "$RUN/repo.txt"
git rev-parse HEAD | tee "$RUN/commit.txt"
cp --reflink=auto "$SOURCE" "$RUN/source.ckpt"
printf '%s  %s\n' "$expected" "$RUN/source.ckpt" | tee "$RUN/source.sha256" | sha256sum -c -
source "$BASE/env/met-sevir/bin/activate"
python -m unittest discover -s tests -p 'test_log_psd.py'
python -m unittest discover -s tests -p 'test_det_swin_met.py'
python - <<'PY'
import os
from pathlib import Path
import torch, yaml
from met_lfm.config import load_config

base, run = Path(os.environ["BASE"]), Path(os.environ["RUN"])
cfg = load_config("configs/det_swin_met_w3s12_log_psd_h20_4gpu.yaml")
data, train = cfg["data_args"], cfg["train_args"]
root = base / "result/sevir-data-zarr"
for kind in ("storm", "random"):
    for part in ("ids.zarr", "data.zarr"):
        assert (root / "vil_latent" / kind / part).is_dir(), (kind, part)
src = torch.load(run / "source.ckpt", map_location="cpu", mmap=True, weights_only=True)
assert (src["epoch"], src["global_step"]) == (160, 24150)
assert src["hyper_parameters"]["model_args"]["backbone"] == "det_swin_met"
assert any(k.startswith("ema.") for k in src["state_dict"])
data["zarr_root"] = str(root)
cfg["model_args"]["vae_checkpoint_path"] = str(base / "model/flowcast/ae_early_stopping_model.pt")
train["warm_start_checkpoint"] = str(run / "source.ckpt")
cfg["eval_args"]["output_dir"] = str(run / "eval")
for name, epochs in [("formal", 20), ("smoke", 1)]:
    train.update(max_epochs=epochs, output_dir=str(run / name))
    (run / f"{name}.local.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
PY
```

## 3. 生成作业脚本并提交

请保留调度器分配的可见卡。以下脚本由一个 Python 主进程启动，Lightning 在节点内创建 4 个 DDP 进程。勿再套用 torchrun 或多任务 srun。Slurm 单任务环境下只为训练子进程移除 SLURM_NTASKS，以免 Lightning 将单任务当成已启动的分布式环境。

```bash
cat > "$RUN/job.sh" <<'BASH'
#!/usr/bin/env bash
set -euo pipefail
RUN=$1
mode=${2:-start}
cd "$(cat "$RUN/repo.txt")"
BASE=$(cat "$RUN/base.txt")
source "$BASE/env/met-sevir/bin/activate"
test "$(git rev-parse HEAD)" = "$(cat "$RUN/commit.txt")"
sha256sum -c "$RUN/source.sha256"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BLOSC_NTHREADS=1
export PYTHONUNBUFFERED=1 PYTORCH_ALLOC_CONF=expandable_segments:True
nvidia-smi
python - <<'PY'
import torch
cards = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
print("Visible GPUs", cards)
assert len(cards) == 4 and all("H20" in c for c in cards) and torch.cuda.is_bf16_supported()
PY
train() { env -u SLURM_NTASKS python -u train.py "$@"; }
case "$mode" in
  start)
    test ! -d "$RUN/formal/checkpoints"
    train --config "$RUN/smoke.local.yaml" --limit-train-batches 18 --limit-val-batches 2 2>&1 | tee "$RUN/smoke.log"
    grep -Fq 'SEVIR windows: train=59031, val=14763' "$RUN/smoke.log"
    grep -Fq 'epoch=160, step=24150' "$RUN/smoke.log"
    grep -F 'TRAIN_MEMORY' "$RUN/smoke.log"
    python - "$RUN" <<'PY'
import csv, math, sys, torch
from pathlib import Path
root = Path(sys.argv[1]) / "smoke"
ckpt = torch.load(root / "checkpoints/last.ckpt", map_location="cpu", mmap=True, weights_only=True)
assert ckpt["global_step"] == 2
values = {}
with next((root / "logs").glob("version_*/metrics.csv")).open() as stream:
    for row in csv.DictReader(stream):
        values.update({k: float(v) for k, v in row.items() if v})
print("Smoke metrics", values)
for k in ("train_loss_epoch", "train_mse_epoch", "train_log_psd_epoch", "val_loss", "val_log_psd", "val_skill"):
    assert math.isfinite(values[k]), k
assert values["train_log_psd_epoch"] > 0
assert math.isclose(values["train_loss_epoch"], values["train_mse_epoch"] + 0.005 * values["train_log_psd_epoch"],
                    rel_tol=1e-5, abs_tol=1e-7)
PY
    train --config "$RUN/formal.local.yaml" 2>&1 | tee "$RUN/formal.log"
    ;;
  resume)
    test -s "$RUN/formal/checkpoints/last.ckpt"
    train --config "$RUN/formal.local.yaml" --resume-from-checkpoint "$RUN/formal/checkpoints/last.ckpt" 2>&1 | tee -a "$RUN/formal.log"
    ;;
  *) exit 2 ;;
esac
BASH
bash -n "$RUN/job.sh"
```

按站点调度方式选择一种提交方法。以下 Slurm 示例在登录节点提交，分区、账户和时限按站点要求补充。

```bash
sbatch --job-name=det-psd-e161 --nodes=1 --ntasks=1 --gres=gpu:4 --cpus-per-task=24 --mem=128G \
    --output="$RUN/slurm-%j.log" "$RUN/job.sh" "$RUN" start
```

若已分配独占的 4 张卡，可在计算节点的持久会话中直接执行 `bash "$RUN/job.sh" "$RUN" start`。两种方法只选一种。调度系统以外的环境同样需要 4 张可见 H20。

## 4. 监控和中断恢复

- 记录短测日志中的 TRAIN_MEMORY、训练与验证损失。遇到哈希不符、窗口数不一致、非有限值或 OOM 时，保存日志并排查，避免自动换权重或随机初始化。如需降低显存，可将短测和正式两份配置同时改为每卡 9、累积 11，短测批数相应改为 22，重新在空目录完整短测。
- 正式日志位于 `$RUN/formal.log`，CSV 位于 `$RUN/formal/logs/version_*/metrics.csv`。预期首轮约 150 步，另存按 val_loss 选出的带编号最佳权重和 last.ckpt。请回传首轮耗时、预计完成时间以及结束时的最优轮次和指标。
- 正式训练中断后确认旧作业已退出、正式 last.ckpt 可读且步数与日志相符。复用原 RUN，提交第 3 节命令时仅将最后的 `start` 改为 `resume`。不要把 H100 源权重或短测权重传给 --resume-from-checkpoint。

## 5. 训练完成后比较同一批预报

在获分配 GPU 的计算节点上执行。先恢复 RUN 为本次运行目录的绝对路径。评估需要原始 VIL 和 FlowCast AE，使用同一份配置、同一批前 200 个事件、4 帧历史、1 个成员、EMA、12 步自由预报。评估输出放在独立目录，无需再提交训练。

```bash
set -euo pipefail
cd "$(cat "$RUN/repo.txt")"
BASE=$(cat "$RUN/base.txt")
source "$BASE/env/met-sevir/bin/activate"
test -r "$BASE/model/flowcast/ae_early_stopping_model.pt"
test -d "$BASE/result/sevir-data-zarr/vil/storm/data.zarr"
test -d "$BASE/result/sevir-data-zarr/vil/random/data.zarr"
shopt -s nullglob
best=("$RUN"/formal/checkpoints/[0-9]*.ckpt)
test "${#best[@]}" -eq 1
python eval.py --config "$RUN/formal.local.yaml" --checkpoint "$RUN/source.ckpt" --output-dir "$RUN/eval/h100"
python eval.py --config "$RUN/formal.local.yaml" --checkpoint "${best[0]}" --output-dir "$RUN/eval/psd"
python - "$RUN" <<'PY'
import json, sys
from pathlib import Path
out = Path(sys.argv[1]) / "eval"
a, b = [json.loads((out / name / "metrics.json").read_text()) for name in ("h100", "psd")]
for k in ("window_digest", "num_samples", "lead_minutes", "thresholds", "use_ema"):
    assert a[k] == b[k], k
for name, r in (("h100", a), ("psd", b)):
    print(name, "windows", r["num_samples"], "CSI-M", r["csi_from_mean_m"], "FSS", r["fss_m_from_mean"])
    for metric in ("csi", "pod", "far"):
        for threshold in ("181", "219"):
            scores = r[metric + "_from_mean_t_dict"][threshold]
            print(name, metric, threshold, "35-60 min", scores[6:12])
PY
```

请回传两份 metrics.json、最优权重路径、训练 CSV 和日志。重点检查 35–60 分钟的 CSI、POD、FAR 以及强回波阈值 181、219，连同总体 CSI-M 和 FSS 一并报告。沿用 H100 划分，2019-06-01 起的验证和测试数据共用，Test200 仅供诊断。与源权重的比较包含继续训练的影响，无法单独归因于 Log PSD；潜空间谱误差变小也不能直接推断强回波命中率提升。
