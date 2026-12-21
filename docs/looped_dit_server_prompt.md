# Looped-DiT 服务器执行任务｜SEVIR 短测、双卡与四卡测速、正式训练

> **给管理员**　请把这份文件完整交给服务器上的 Agent，并告诉它「请按文件逐项执行，满足条件就直接启动四卡正式训练，最后用中文回报实测结果」。无需手动改配置或逐条运行命令。

## 给服务器 Agent 的指令

你负责在服务器上实际执行训练任务。先从 GitHub 更新代码，用小模型验证训练链路，再将 Looped-DiT 放大到约 **251M 可训练参数**，实测双卡和四卡的数据加载及训练速度。调优 CPU、内存和显存，要求正式训练时**每张 GPU 的显存占用都超过 80%**。四卡供数充足、运行稳定且比双卡快时，直接用四卡正式训练。

请按顺序执行，把命令、日志、最终 YAML 和实测结果保存到本次任务专属目录。对能自行排查的问题，修复后重测。没有实测的项目写「未测」并给出原因。只使用获分配的资源，保留现有训练、工作区改动和数据，不向 GitHub 推送服务器改动。

## 1. 获取 GitHub main，确认环境与数据

仓库为 [panqyu/chaosbench_precipitation_met](https://github.com/panqyu/chaosbench_precipitation_met)，分支为 `main`。Looped-DiT 已在提交 `60398eacafa960253431c7b11a957d2aa01501f9` 加入，允许使用包含它的更新版 `main`。请核对仓库名称，训练入口为本仓库根目录的 `train.py`。

已有仓库先检查远端、分支、工作区和运行中的作业。仅在远端正确、当前为干净的 `main` 且没有作业依赖此目录时原地快进。其他情况在新的独立目录克隆 `main`，保留原目录。以下是 Bash 命令，按现场选择路径。

```bash
git remote -v
git status --short --branch
git fetch origin refs/heads/main:refs/remotes/origin/main
# 仅在满足原地更新条件时执行
git merge --ff-only origin/main
```

需要独立副本时，改用以下命令，在有写权限的目录执行。

```bash
git clone --branch main --single-branch https://github.com/panqyu/chaosbench_precipitation_met.git "met-loop-$(date +%Y%m%d-%H%M%S)"
```

进入选定的仓库根目录。确认 `HEAD` 与 `origin/main` 一致，记录完整提交号。若历史不完整，先补齐所需历史再检查。

```bash
git rev-parse HEAD origin/main
git merge-base --is-ancestor 60398eacafa960253431c7b11a957d2aa01501f9 HEAD
test -f configs/looped_dit_sevir.yaml && test -f met_lfm/looped_dit.py
nvidia-smi
nvidia-smi topo -m
nproc
free -h
df -h . /dev/shm
```

优先复用现有训练环境。参考 `README.md`、`docs/h20_sevir.md` 和 `requirements.txt`。确认容器或调度器给出的 GPU、CPU 和内存配额，以及磁盘空间、共享内存、CUDA、BF16、PyTorch、Lightning、Zarr 和 NCCL。记录实际可用的 GPU 编号与互联，避免与其他作业争抢资源。

- 参考根目录为 `/data3/h20_docker_train`。若部署不同，检查现有配置、`SEVIR_BASE` 和 `.sevir/`，以服务器实际路径为准。
- 训练和验证使用预计算的 SEVIR VIL latent。检查 `vil_latent/{storm,random}/{data.zarr,ids.zarr}`，单事件形状应为 `[49,4,48,48]`。配置的 `zarr_root` 是包含 `vil_latent` 的父目录。
- 用真实 Dataset 核对划分。完整缓存参考为训练 51,447 个窗口、验证 13,710 个窗口，像素域 12 帧测试 14,763 个窗口。发现差异先核查日期、步长、缺失值筛选和缓存覆盖，防止误用小样本目录。
- 像素评估另需 `vil/{storm,random}/` 和 FlowCast AE 权重。缺少这两项时记录原因，仍可继续完整的 latent 训练与测速。若训练或验证缓存缺失、不完整，先排查挂载和路径，禁止用随机数据代替正式验收。

## 2. 生成独立配置并通过小模型短测

下列命令使用同一个 Bash 环境。请先按实际部署修正路径。选择本次作业允许使用的单卡、双卡、四卡集合，分别设置 `GPU1`、`GPU2`、`GPU4` 为相应的逗号分隔设备列表。遵守调度器的可见设备限制，双卡尽量取四卡的子集。

```bash
export BASE="${SEVIR_BASE:-/data3/h20_docker_train}"
source "$BASE/envs/met-sevir/bin/activate"
export ZARR="$BASE/data/sevir-data-zarr"
export AE="$BASE/checkpoints/flowcast/ae_early_stopping_model.pt"
export RUN="$BASE/runs/looped_dit_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$RUN"
git rev-parse HEAD > "$RUN/commit.txt"
python -m unittest discover -s tests -v
```

若测试和环境检查通过，执行下方脚本。原始 YAML 的相对路径以 YAML 所在目录为基准。用仓库的 `load_config` 先解析为绝对路径，再将副本放入本次输出目录。保留仓库里的日期划分、归一化统计量、采样步长和训练目标。

```bash
python - <<'PY'
import os
from copy import deepcopy
from pathlib import Path
import yaml
from met_lfm.config import load_config

run = Path(os.environ["RUN"]).resolve()
base = load_config("configs/looped_dit_sevir.yaml")
base["data_args"].update(zarr_root=str(Path(os.environ["ZARR"]).resolve()),
                         latent_store="vil_latent", in_frames=13, out_frames=1)
base["model_args"]["vae_checkpoint_path"] = str(Path(os.environ["AE"]).resolve())
for tag, devices in [("smoke", 1), ("251m_1gpu", 1), ("251m_2gpu", 2), ("251m_4gpu", 4)]:
    cfg = deepcopy(base)
    if tag != "smoke":
        cfg["model_args"].update(backbone="looped_dit", dim=768, num_heads=12,
                                 patch_size=2, loop_split=[6, 5, 6], num_loops=4,
                                 use_xsa=True, deep_supervision=True, use_ema=True)
    cfg["train_args"].update(accelerator="gpu", devices=devices, precision="bf16-mixed",
                             batch_size=2 if tag == "smoke" else 1, num_workers=2,
                             output_dir=str(run / tag))
    (run / f"{tag}.local.yaml").write_text(
        yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
PY
```

用默认约 6M 的小模型在单卡上跑 **20 步训练和 5 批验证**。每次重试使用新输出目录并保留失败日志。任一必要命令失败时先排查，修复后再继续。

```bash
set -o pipefail
CUDA_VISIBLE_DEVICES="${GPU1:?请先设置单卡编号}" python train.py \
  --config "$RUN/smoke.local.yaml" --max-steps 20 \
  --limit-train-batches 20 --limit-val-batches 5 \
  --output-dir "$RUN/smoke" 2>&1 | tee "$RUN/smoke.log"
```

请用一个真实 batch 做额外检查，可在本次目录写小型诊断脚本或使用钩子。

- 输入历史为 `[B,13,4,48,48]`，目标为 `[B,1,4,48,48]`。训练预测下一帧，评估时才自回归生成 12 帧。
- 调用 `model.velocity(history, x_s, t, return_exits=True)`，应有 4 个形状为 `[B,4,48,48]` 的有限速度预测。每轮隐藏状态进入下一轮，4 次读出共用 Post 和速度头。训练损失为末轮 MSE 加前三轮 MSE 的平均值，验证用 EMA 的末轮输出。
- 检查前向、反向、优化器更新、EMA 和验证损失。输出头零初始化，首步主干梯度可能为零。至少完成一次参数更新后，再检查共享 Core 与历史分支是否有有限、非零的梯度。检查训练参数确实变化，且无 NaN、Inf 或 OOM。
- 确认 `checkpoints/last.ckpt` 和按 `val_loss` 选出的最佳模型可读取。若像素数据和 AE 齐全，执行以下单样本推理，检查 `metrics.json` 的 12 个预报时效及有限输出。短测数值只用于判断链路通断。

```bash
CUDA_VISIBLE_DEVICES="$GPU1" python eval.py --config "$RUN/smoke.local.yaml" \
  --checkpoint "$RUN/smoke/checkpoints/last.ckpt" --device cuda \
  --limit-samples 1 --loops 4 --steps 2 --members 2 --rollout 12 \
  --output-dir "$RUN/smoke_eval"
```

## 3. 放大到约 251M，先做单卡验收

大模型配置已在上一步生成。关键参数如下。

| 项目 | 设置 |
|---|---|
| 骨干、宽度、头数 | `looped_dit`，`dim=768`，`num_heads=12`，每头 64 维 |
| 潜空间与切块 | `latent_size=48`，`patch_size=2`，历史与目标各 576 个 token |
| 结构 | `loop_split=[6,5,6]`，共享的 5 个 Core 块循环 4 次 |
| 训练功能 | XSA、深度监督、EMA 全部开启，`bf16-mixed` |
| 可训练参数 | 预期 251,083,408，允许范围 200M–300M |

用 `MeTLFM` 实例化后打印 `sum(p.numel() for p in model.parameters() if p.requires_grad)`。冻结的 EMA 副本不计入参数量，共享的 Core 只计一次。若与预期不同，先核对代码、配置和统计口径。

```bash
CUDA_VISIBLE_DEVICES="$GPU1" python train.py --config "$RUN/251m_1gpu.local.yaml" \
  --batch-size 1 --max-steps 10 --limit-train-batches 10 --limit-val-batches 2 \
  --output-dir "$RUN/251m_single_check" 2>&1 | tee "$RUN/251m_single_check.log"
```

按小模型标准复查四轮前向、梯度、训练、EMA、验证和保存。若发生 OOM，先检查占卡进程及实际配置。保持 200M–300M 可训练参数和四轮深度监督，解决问题后再做多卡测试。

## 4. 双卡和四卡分别测速，找出供数瓶颈

### 启动和调优

- 用 `251m_2gpu.local.yaml` 和 `251m_4gpu.local.yaml` 分别运行。每组只启动一次 `python train.py`，由 Lightning 启动 DDP。检查 `world_size`、每个进程绑定的 GPU 和分布式采样。入口没有 `--devices` 参数，必须显式传 `--config` 才会选中 Looped-DiT。
- `batch_size` 和 `num_workers` 均按每个进程计。保持每卡一个进程、每步更新一次，无梯度累积。先测相同每卡 batch 和 workers 的双卡与四卡，再分别寻找各自最快的稳定配置。各组串行执行，避免相互抢占磁盘、CPU 或显存。
- 每卡 batch 从 1、2、4、8 逐步增大，接近上限后细调。等 AdamW 状态建立、DDP 和 CUDA 预热完成，再按卡监控。优先选择每卡稳定在 **82%–92%** 且吞吐高的配置，保留验证与保存的余量。若 OOM，退出本次测试进程，降低 batch 重测。
- 在 CPU、内存及共享内存配额内，逐步测试每进程 0、2、4、8、12、16 个 workers，吞吐进入平台期就停止增加。检查 CPU 亲和性、NUMA、OpenMP/MKL 与 Zarr 解压线程，防止多进程造成线程过量。同步监控 RAM、页缓存、交换、磁盘读取、I/O 等待和 `/dev/shm`，避免换页和预取队列过大。
- 仓库 GPU 路径已启用 `pin_memory`，有 workers 时启用 `persistent_workers`。如有必要，在本地测速脚本里测试 `prefetch_factor`（仅 workers > 0 时）或使用获准的本地 SSD 缓存。任何提速改动都要在正式训练入口复现并复测，保存修改记录。禁止用无效张量、额外进程或空转占用显存。

### 统一测量方法

可在 `$RUN` 中编写最小测速脚本，复用仓库的 Dataset、模型、优化器和训练逻辑。对候选配置先短筛，再对同批量对照组和各自最优组执行下列三项测量。

| 测试 | 操作 | 记录 |
|---|---|---|
| 纯数据加载 | 各 rank 按真实训练方式分片、打乱、读取 Zarr 并组 batch，消费 CPU batch，不做模型计算 | 全局 samples/s、批次等待 p50/p95、CPU/RAM、磁盘读速 |
| 训练计算上限 | 各 rank 预先把真实 batch 放到对应 GPU，重复完整训练步骤，每步重新采样时间和噪声 | 全局吞吐 `S_cached`、ms/step |
| 真实端到端训练 | 用正常 DataLoader 读取、传输到 GPU 并训练，包含 DDP 同步、反向、裁剪、AdamW 和 EMA | 全局吞吐 `S_real`、ms/step、数据等待、每卡资源占用 |

每项预热至少 30 步，再连续计时至少 100 步。训练的两项测试使用相同模型、精度、每卡 batch、卡数和训练逻辑。排除编译、初始化、验证及 checkpoint 写盘时间。计时区间首尾对齐 rank，GPU 训练在边界执行 CUDA 同步，避免每步强制同步。使用最慢 rank 的区间耗时和实际总样本数，边界结果复测。

- **训练吞吐** = 计时区间所有 rank 处理的样本总数 ÷ 区间秒数。使用完整批次时，全局 batch = 每卡 batch × 卡数。
- **供数比** = 同配置下 `S_real / S_cached`。建议以 **≥90%** 作为供数通过标准，≥95% 为理想。结合等待时间、GPU 空闲和多次实测判断。低于 90% 时优先排查读盘、解压、CPU、预取、主机到显卡的传输，再复测。
- **四卡加速比** = `S_real(4) / S_real(2)`。相同每卡 batch 下，扩展效率 = 加速比 ÷ 2，参考目标 ≥80%。若供数比高而扩展效率低，排查 NCCL、卡间拓扑、进程绑定和慢 rank。
- **显存占用率** = 稳态本作业每卡实际占用显存 ÷ 该卡总显存。用 `nvidia-smi` 连续采样，逐卡报告稳态中位数和峰值，同时报告 PyTorch 的峰值 allocated、reserved 和 GPU 计算利用率。排除其他进程的显存。单次峰值或全卡平均值不能作为通过依据。

## 5. 满足条件后直接启动四卡正式训练

逐项确认以下条件。供数比和显存目标区间为本次建议的操作标准，**每卡显存超过 80%** 是明确要求。

- [ ] 小模型和大模型训练链路均通过，参数量在 200M–300M 之间。
- [ ] 真实四卡 DDP 运行稳定，四张卡各自的稳态显存占用率均大于 80%，无 OOM、非有限损失、明显换页或通信异常。
- [ ] 四卡供数比 ≥90%，复测没有持续等数据，调优后四卡的真实总吞吐高于调优后的双卡。
- [ ] 已用选中的四卡配置走通实际训练入口、验证和 checkpoint 保存，确认资源可持续使用，输出目录和磁盘空间可用。

**全部通过就立即启动四卡正式训练，无需再等管理员确认。** 若未通过，先针对瓶颈优化并复测。仍未通过时回报最佳结果及具体障碍，保留双卡方案供选择，暂不自行启动双卡长训。

将已实测的四卡配置另存为 `$RUN/formal_4gpu.local.yaml`，写入最终的每卡 batch、workers 和实际生效的优化设置。保持 `devices: 4`、`max_epochs: 100`、`seed: 42`、BF16 混合精度、AdamW、学习率和权重衰减均为 `0.0001`、梯度裁剪 1.0、EMA 0.999、`fm_sigma: 0.01`。记录全局 batch，不自动按卡数放大学习率。

在调度器或持久化 `tmux` 会话内进入仓库根目录，恢复虚拟环境、`RUN`、`GPU4` 和实测的线程设置。确认无重复作业，首次正式训练从随机初始化开始，使用全量训练与验证，去掉所有短测限制和断点参数。

```bash
set -o pipefail
CUDA_VISIBLE_DEVICES="${GPU4:?请先设置四卡编号}" python train.py \
  --config "${RUN:?请先恢复本次任务目录}/formal_4gpu.local.yaml" \
  --output-dir "$RUN/formal_4gpu" 2>&1 | tee "$RUN/formal_4gpu.log"
```

启动后先报告任务 ID 和日志路径。持续检查至第一个完整 epoch 完成验证、保存 `last.ckpt` 与最佳 checkpoint，并确认下一轮继续训练。重定向日志时可能没有进度条，检查 `formal_4gpu/logs/version_*/metrics.csv`、GPU 状态和 `formal_4gpu/checkpoints/`。只有同一次正式作业意外中断时才用 `--resume-from-checkpoint` 恢复该作业的 `last.ckpt`。

## 6. 按此格式回报实测结果

先用一句话说明四卡是否存在数据瓶颈，以及正式训练是否已经启动。随后提供提交号、硬件与配额、数据路径与窗口数、模型参数量、两次单卡短测结论和下表。每行写实测值。

| 方案 | 每卡 batch / workers | 全局 batch | 加载 samples/s | 缓存训练 samples/s | 真实训练 samples/s | ms/step | 供数比 | 逐卡显存占比 | 逐卡 GPU 利用率 |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| 双卡同批量 | | | | | | | | | |
| 四卡同批量 | | | | | | | | | |
| 双卡最优 | | | | | | | | | |
| 四卡最优 | | | | | | | | | |

补充四卡加速比、扩展效率、数据等待 p50/p95、逐卡显存峰值、CPU/RAM 峰值、磁盘吞吐和选择该配置的理由。若已开训，给出任务 ID、GPU 编号、实际启动命令、最终配置、日志、CSV 和 checkpoint 的绝对路径，以及首轮训练与验证损失、单轮耗时和预计训练时长。若未开训，明确哪一项未通过、已尝试的修复和仍需管理员提供的资源。
