# Pure Swin-MeT-768 服务器测试与训练单

请在已准备好 SEVIR 的 Linux 服务器上，先验证代码和数据，再做多卡短测。短测通过、每张卡稳态显存占用率均达到 80% 以上且数据加载能跟上训练后，在同一环境启动正式训练，回传作业号和日志位置。建议沿用基线的单机 4 卡 H20，启动器也支持单机 2、6、8 卡。所有命令均使用 Bash，保留调度器分配的 `CUDA_VISIBLE_DEVICES`。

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

### 2.1 功能与多卡短测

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
bash scripts/h20/run768.sh probe 2>&1 | tee -a "$RUN/probe.log"
grep 'H20_MEMORY' "$RUN/probe.log"
tail -n 1 "$RUN"/train/probe.*/events.jsonl
```

确认短测正常退出，末条记录为 `event=epoch`、`global_step=3`，`train_loss` 和 `val_loss` 有限，每个 rank 均有显存记录。记录每卡峰值、训练和验证用时。现有启动器在双卡和四卡短测时要求每卡显存占比超过 80%。若出现 `Check GPU memory target`，回传每卡 `H20_MEMORY` 记录，注明这是占用率检查。若短测失败、出现 OOM、非有限损失、数据异常或 NCCL 错误，保留现场并回传日志，暂缓正式训练。

### 2.2 正式训练前的资源验收

**按正式作业的卡数和资源配额实测。每张卡的稳态显存占用率需达到 80% 以上，数据加载和传输应能跟上训练。** 在满足这两个条件的组合中，选择真实训练吞吐最高、主机内存仍有余量的一组。CPU 和内存优先用于并行读取、解压、预取和文件缓存，避免过多进程争抢核心或触发换页。

#### 先核对 CPU、内存与存储

在调度器分配的作业内检查可用资源。以作业的 CPU 和内存限额为准，`free` 等命令可能显示整台主机的容量。

```bash
{
  nproc
  grep -E 'Cpus_allowed_list|Mems_allowed_list' /proc/self/status
  free -h
  df -h /dev/shm "$SEVIR_BASE/result/sevir-data-zarr"
  nvidia-smi --query-gpu=uuid,name,memory.total --format=csv
} | tee "$RUN/resources.log"
```

- **按 CPU 配额比较加载并发度**，先测默认的每个 rank 8 个 `num_workers`，再按配额对比 4、8、12 等档位。四卡默认训练加载器共 32 个 worker，验证加载器启动后两组常驻进程合计可达 64 个。为训练主进程和通信留出 CPU，检查各 rank 的绑核和 NUMA 分布。启动器已将 Blosc、OMP、MKL、OpenBLAS 的线程数设为 1。
- **监测主机内存与 I/O**，保留 `pin_memory` 和有 worker 时的 `persistent_workers`。用 `vmstat 1`、`iostat -xz 1`（若已安装）观察 CPU 等待、换页和存储延迟，同时检查作业内存峰值及 `/dev/shm` 余量。内存充足时利用页缓存复用 Zarr 数据。共享存储延迟高时可在获配的本地 NVMe 上缓存同一份数据，核对完整性并在首次开训前固定路径。发生持续换页或共享内存不足时先降低并发。
- **确认调优参数生效**，将实测选定值写入 `$MET_CONFIG` 的 `train_args.num_workers` 并保存各组记录。当前入口没有读取 YAML 中的 `prefetch_factor`。若需调整预取深度，应在服务器专用副本中修改 DataLoader，记录差异并用正式入口复测。

#### 对照测速，判断是否在等数据

现有 `probe` 用于验证训练链路。请在 `$RUN` 下单独保存测速程序和结果，复用 `WindowBatches`、`PlanMeT` 和正式 DDP 配置。每组预热 5 次完整更新，再计时 20 次完整更新。固定初始权重、种子、微批形状和卡数，计时边界同步各 rank 和 CUDA，排除初始化、验证和保存时间。每组全局吞吐为 `20 × 408 ÷ 最慢 rank 的计时秒数`。

| 测量项 | 做法与记录 |
|---|---|
| GPU 计算对照 `S_cached` | 每个 rank 在 GPU 上预放对应形状的真实微批，重复使用并重新采样噪声和流时间。保留反向、DDP 同步、裁剪、AdamW 和 EMA |
| 真实训练 `S_real` | 从 SEVIR Zarr 正常加载，包含解压、归一化和主机到 GPU 传输，执行相同训练流程。各档 worker 使用相同窗口顺序，记录缓存冷热状态、窗口/秒及各 rank 等待下一批的 P50、P95 |

**建议以 `S_real / S_cached ≥ 90%` 且各 rank 无持续等数据作为供数达标依据。** 若未达标，结合等待时间和 GPU 计算利用率的下降时段，分别检查存储、CPU 解压、预取、传输和最慢 rank，调优后复测。若两组均慢且取批等待很短，检查 DDP 通信和计算耗时。

#### 逐卡验收显存

- 在**真实训练**计时段每秒采集一次。用 `nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv` 或 NVML，按 GPU UUID 和本作业 PID 汇总。每卡显存占用率为本作业在该卡占用的显存除以该卡总显存。逐卡报告稳态中位数和峰值，另列 GPU 计算利用率。
- **每张卡的稳态中位数均须 ≥ 80%**。排除其他作业、预热、验证、保存和测速对照缓存。整机平均值、单次峰值和 `reserved_peak` 均不能单独证明达标。双卡、四卡还需通过原有 `probe` 的严格 `> 80%` 检查。六卡、八卡同样执行人工逐卡验收。
- 当前 PyTorch 分配器的进程显存上限为 84%，保留验证和保存余量。显存占用未达标时先核对实际微批、GPU 型号和采样口径。`batch_size: 26` 是上限，实际微批由 `WindowBatches` 分片决定。若需增大训练微批，须同步校验分片、累积次数、损失缩放和预检，保持每次完整更新 408 个窗口、尾批 39 个窗口无重漏。禁止空占显存或绕过检查。

达标后用选定配置重跑 `check` 和 `probe`，确认正式入口与测速配置一致。若仍未达标，回传逐卡数据、瓶颈和已尝试的配置，暂缓开训。

## 3. 正式训练

功能短测和资源验收均通过后，在调度器的正式作业中运行。启动器自行执行单机 DDP，无需再套一层 `torchrun`。四卡时每次完整更新累积 4 个微批。第 1 轮完成后核对 `global_step=127`、有限损失、`checkpoints/best.ckpt` 和每轮用时。

```bash
set -euo pipefail
cd "$RUN/code"
bash scripts/h20/run768.sh start 2>&1 | tee -a "$RUN/train.log"
```

训练目录为 `$RUN/train`。`events.jsonl` 记录进度、损失、耗时、早停计数和保存文件，`logs/` 保存 CSV。`last.ckpt` 每 2 轮更新，暂停或结束时也保存。若训练到达第 100、200、300 轮，分别保留对应快照。

**正式训练期间继续逐秒采样**，按轮统计每张卡在稳定训练阶段的显存占用中位数和峰值。首轮及换卡、恢复或调整资源后重点复核 CPU、内存、取批等待和吞吐。从 `events.jsonl` 读取 `train_s`，用 `51447 / train_s` 计算整轮训练吞吐（窗口/秒），单列 `val_s`。如任一卡稳态显存低于 80%、反复出现等待数据造成的 GPU 空闲或持续换页，记录对应时段和 rank，按第 4 节安全暂停，调优复测后再恢复。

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

随作业号回传资源实测表，按 worker 档位、最终配置和正式首轮各填一行。正式首轮可引用同配置的计算对照，注明测量时段。

| 阶段与卡数 | CPU 配额 / 每 rank worker | RAM 峰值 / 共享内存余量 | 各卡显存中位数 / 峰值 | 各卡计算利用率 | 取批 P50 / P95 | 真实 / 缓存吞吐（窗口/秒） | 吞吐比与结论 |
|---|---|---|---|---|---|---|---|
| 待填 | | | | | | | |

请回传 Git 提交号、`RUN` 路径、作业号、GPU 型号与卡数、单测和短测结果、首轮损失及用时。结束后补充最佳轮次、`val_loss`、停止原因、断点和 `metrics.json` 路径。日志、数据和权重保留在服务器。
