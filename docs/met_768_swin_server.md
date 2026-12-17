# Pure Swin-MeT-768 服务器测试与训练单

请在已准备好 SEVIR 的 Linux 服务器上，先验证代码和数据，再做多卡短测。短测通过后，在同一环境启动正式训练，回传作业号和日志位置。建议沿用基线的单机 4 卡 H20，启动器也支持单机 2、6、8 卡。所有命令均使用 Bash，保留调度器分配的 `CUDA_VISIBLE_DEVICES`。

## 实验设置

使用 [met_sevir_768_swin.yaml](../configs/met_sevir_768_swin.yaml) 从头训练。已有旧版 Swin 检查点时，请用 [正则化续训操作单](met_768_swin_resume.md)，跳过本页的从头训练流程。

| 项目 | 核对值 |
|---|---|
| 空间注意力 | 24×24 token，18 层均为 8×8 窗口。奇数层不移位，偶数层沿两轴移位 4 个 token，共 9 对，无全局层 |
| 记忆 | 宽度 768，16 个头，第 6、12 层后接 512 维 PreLN-GRU。窗口在边界截断，恢复原始位置后更新记忆 |
| 目标 | 13 帧历史预测 1 帧，单步速度 MSE，关闭 Fourier AP 和训练 rollout，不加载旧模型 |
| 优化 | AdamW，学习率 `1e-4`，权重衰减 `0.01`，DropPath 从 0 线性递增至 0.2，梯度裁剪 1.0，BF16，EMA 0.999，种子 42 |
| 批量与选点 | 每卡微批上限 26，有效批量 408。每轮验证，按 EMA 单步 `val_loss` 最小值保存，连续 32 轮未改善早停，最多 300 轮 |

## 1. 准备独立目录和配置

先在可写目录中执行。若数据根目录不在当前目录的 `.sevir`，请先导出已有的 `SEVIR_BASE` 绝对路径。数据布局见[服务器数据准备指南](h20_sevir.md)。以下命令沿用已有环境和数据，只在本次新目录中生成配置、日志与断点。

```bash
set -euo pipefail
SEVIR_BASE="$(realpath "${SEVIR_BASE:-$PWD/.sevir}")"
export SEVIR_BASE
source "$SEVIR_BASE/env/met-sevir/bin/activate"
mkdir -p "$SEVIR_BASE/result/runs"
RUN="$(mktemp -d "$SEVIR_BASE/result/runs/met_sevir_768_swin.XXXXXXXX")"
export RUN
git clone --branch main --single-branch https://github.com/panqyu/chaosbench_precipitation_met.git "$RUN/code"
cd "$RUN/code"
git rev-parse HEAD | tee "$RUN/commit.txt"
export MET_CONFIG="$RUN/met_sevir_768_swin.local.yaml"
python - <<'PY'
import os
from pathlib import Path
import yaml
from met_lfm.config import load_config

base, run = Path(os.environ["SEVIR_BASE"]), Path(os.environ["RUN"])
cfg = load_config("configs/met_sevir_768_swin.yaml")
cfg["model_args"]["vae_checkpoint_path"] = str(base / "model/flowcast/ae_early_stopping_model.pt")
cfg["data_args"]["zarr_root"] = str(base / "result/sevir-data-zarr")
cfg["train_args"]["output_dir"] = str(run / "train")
cfg["eval_args"]["output_dir"] = str(run / "eval")
with Path(os.environ["MET_CONFIG"]).open("x", encoding="utf-8") as f:
    yaml.safe_dump(cfg, f, sort_keys=False)
print("RUN =", run)
PY
```

保留打印的 `RUN` 绝对路径。以下各节在同一 Shell、同一份代码下执行。若短测和训练分为两个调度作业，在新作业中按第 4 节恢复环境，勿重新创建 `RUN`。

## 2. 测试与验收

```bash
set -euo pipefail
nvidia-smi
python -m unittest discover -s tests -v 2>&1 | tee "$RUN/tests.log"
bash scripts/h20/run768.sh check 2>&1 | tee "$RUN/check.log"
```

- 单测应显示 `OK`。`test_swin_met.py` 核对 18 层排布、边界掩码参考结果与梯度、训练反向、EMA 滚动以及评估配置错配。
- `check` 应显示 `params=133974288`、`train=51447`、`val=13710`、`steps_per_epoch=127`、`tail=39`。首次开训应有 `next_epoch=1`、`resume=null`。若不一致，请先核查代码版本、数据路径和输出目录。

在分配到 GPU 的作业内运行完整模型短测。短测使用 1,224 个训练窗口，执行 3 次优化器更新，再验证 408 个窗口。结果位于 `train/probe.*/`，不会写入正式训练权重。

```bash
set -euo pipefail
echo "Allocated GPUs: ${CUDA_VISIBLE_DEVICES:?请在调度器分配的 GPU 作业内运行}"
bash scripts/h20/run768.sh probe 2>&1 | tee "$RUN/probe.log"
grep 'H20_MEMORY' "$RUN/probe.log"
tail -n 1 "$RUN"/train/probe.*/events.jsonl
```

确认短测正常退出，末条记录为 `event=epoch`、`global_step=3`，`train_loss` 和 `val_loss` 有限，每个 rank 均有显存记录。记录每卡峰值、训练和验证用时。现有启动器在双卡和四卡短测时要求每卡显存占比超过 80%。若出现 `Check GPU memory target`，回传每卡 `H20_MEMORY` 记录，注明这是占用率检查。若短测失败、出现 OOM、非有限损失、数据异常或 NCCL 错误，保留现场并回传日志，暂缓正式训练。

## 3. 正式训练

短测通过后在调度器的正式作业中运行。启动器自行执行单机 DDP，无需再套一层 `torchrun`。四卡时每次完整更新累积 4 个微批。第 1 轮完成后核对 `global_step=127`、有限损失、`checkpoints/best.ckpt` 和每轮用时。

```bash
set -euo pipefail
cd "$RUN/code"
bash scripts/h20/run768.sh start 2>&1 | tee -a "$RUN/train.log"
```

训练目录为 `$RUN/train`。`events.jsonl` 记录进度、损失、耗时、早停计数和保存文件，`logs/` 保存 CSV。`last.ckpt` 每 2 轮更新，暂停或结束时也保存。若训练到达第 100、200、300 轮，分别保留对应快照。

## 4. 查看、暂停或恢复

在新终端先设置已记录的 `RUN` 和 `SEVIR_BASE`，再执行以下命令。

```bash
set -euo pipefail
source "$SEVIR_BASE/env/met-sevir/bin/activate"
cd "$RUN/code"
export MET_CONFIG="$RUN/met_sevir_768_swin.local.yaml"
test "$(git rev-parse HEAD)" = "$(cat "$RUN/commit.txt")"
bash scripts/h20/run768.sh status
```

需要暂停时执行 `bash scripts/h20/run768.sh pause`，等待本轮验证、保存和进程退出。恢复时使用原 `RUN` 和原配置，先执行 `check` 核对恢复路径与轮次，再执行第 3 节。请勿用全局 MeT 或其他实验的断点续训。

## 5. 训练后验证与回传

训练结束后可在单卡作业中用最佳 EMA 做两条真实验证样本的完整预报，确认 AE 解码与指标输出正常。该短测只验证流程。正式比较请在相同验证集、集合数和种子下运行两组模型，移除 `--limit-samples 2` 并另设输出目录。

```bash
set -euo pipefail
python eval.py --config "$MET_CONFIG" --checkpoint "$RUN/train/checkpoints/best.ckpt" \
  --device cuda --split val --limit-samples 2 --rollout 12 --steps 10 --members 4 \
  --batch-size 1 --seed 42 --output-dir "$RUN/eval/val_smoke" 2>&1 | tee "$RUN/val_smoke.log"
```

请回传 Git 提交号、`RUN` 路径、作业号、GPU 型号与卡数、单测和短测结果、首轮损失及用时。结束后补充最佳轮次、`val_loss`、停止原因、断点和 `metrics.json` 路径。日志、数据和权重保留在服务器。
