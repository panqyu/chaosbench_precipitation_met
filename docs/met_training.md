# SEVIR · MeT 768 多卡训练

[训练进度](../metrics/README.md) · [配置模板](../configs/met_sevir_768.yaml) · [数据准备](h20_sevir.md)

## 训练设置

使用 13 帧历史 latent 预测下一帧。模型为 18 层 MeT，宽度 768，16 个注意力头，第 6 和 12 层使用记忆模块。可训练参数共 133,974,288 个。优化器为 AdamW，学习率 `1e-4`，混合精度为 BF16，EMA 衰减率为 0.999。

每轮覆盖 51,447 个训练窗口和 13,710 个验证窗口。每次完整更新使用 408 个窗口。每轮最后一次更新只剩 39 个窗口，按实际样本数加权，合计 127 次参数更新。验证使用 EMA 权重，按全验证集样本数汇总损失。

| GPU 数 | 每卡一次更新内的批次 | 梯度累积次数 | 完整更新样本数 |
|---:|---|---:|---:|
| 2 | 4 × 26 + 4 × 25 | 8 | 408 |
| 4 | 2 × 26 + 2 × 25 | 4 | 408 |
| 6 | 2 × 23 + 1 × 22 | 3 | 408 |
| 8 | 1 × 26 + 1 × 25 | 2 | 408 |

切换卡数时保留全局批量和学习率。6 卡使用 18 个小批次，其他卡数使用 16 个。分组方式和浮点计算顺序可能改变，结果不保证逐位相同。

## 随机 Rollout 微调 · 仅监督末步

使用[随机 Rollout 配置](../configs/met_sevir_768_stochastic_rollout.yaml)。每个微批根据种子、轮次和批次编号抽取一次 K，各卡共享 K，生成噪声和流时间仍独立采样。K 包含最后一次受监督的预测，期望为 3 步。Lightning CSV 的 `train_rollout_k` 记录每轮按样本加权的实际均值。

| 预报步 K | 1 | 2 | 3 | 4 | 6 | 9 | 12 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 预报时效（分钟） | 5 | 10 | 15 | 20 | 30 | 45 | 60 |
| 采样概率 | 40% | 20% | 15% | 10% | 5% | 5% | 5% |

在线网络从高斯噪声出发，逐帧生成前 K−1 帧。每帧执行 10 步 Euler 积分，生成时关闭梯度。每次用预测替换窗口中最早的一帧，始终按时间顺序保留最近 13 帧。K=12 时，最后一次预测的条件是 2 帧观测和 11 帧预报。仅第 K 帧真值参与流匹配，重新采样噪声和流时间，计算一次 V-Pred MSE。K=1 直接执行原单步训练。全程关闭 AP 和深监督。

训练窗口需容纳 13 帧历史和 12 帧未来，`out_frames` 保持 1。训练集共 46,411 个窗口，每轮更新 114 次，尾批 307 个窗口。验证仍在 13,710 个窗口上计算 EMA 单步速度 MSE。训练期间不启动额外的多步评估。完成 50 轮后，再对基线、已保存的各轮快照和 `best.ckpt` 统一运行 `eval.py --split val --rollout 12`，保持验证窗口、集合成员数、积分步数和种子相同。

首次启动前核对 `train_args.warm_start_checkpoint`，默认读取 `.sevir/result/runs/met_sevir_768/checkpoints/best.ckpt`。基线 EMA 同时初始化在线网络和 EMA，重新创建优化器并从第 1 轮开始。微调断点写入 `.sevir/result/runs/met_sevir_768_stochastic_rollout/checkpoints/`。学习率为 `1e-5`，固定微调 50 轮，H20 共更新 5,700 次。`patience: 50` 保留最佳权重记录，正常训练不会因单步验证损失停滞而提前结束。H20 每 5 轮额外保存一份快照，从 `epoch_005.ckpt` 到 `epoch_050.ckpt`。

在已激活环境并分配 GPU 的服务器上，使用下面的配置执行预检和短测。通过后，保持同一个 `MET_CONFIG`，执行 `bash scripts/h20/run768.sh start`。再次启动时，H20 优先恢复微调目录自己的完整断点。

```bash
export MET_CONFIG=configs/met_sevir_768_stochastic_rollout.yaml
bash scripts/h20/run768.sh check
bash scripts/h20/run768.sh probe
```

## 单步训练 · FM + Fourier AP

[MeT-768 AP 配置](../configs/met_sevir_768_ap.yaml) 只在第 18 层的最终速度头计算 `train_loss = train_fm_loss + 0.05 * train_ap_loss`。两项共用一次前向。训练窗口仍为 13 帧输入、1 帧目标，`rollout_weight: 0.0`，不启用深监督。`val_loss` 仍为 EMA 单步速度 MSE，`eval_args.rollout: 12` 只用于评估。

按下方运行步骤启动时，将 `MET_CONFIG` 设为 `configs/met_sevir_768_ap.yaml` 或其本地副本。训练和评估目录均以 `met_sevir_768_ap` 命名，与基线和两步实验分开。

## 可选的 Fourier AP 与两步 Rollout 训练

[独立实验配置](../configs/met_sevir_768_ap_rollout.yaml) 使用单独的训练和评估目录。保持 `out_frames: 1`，每次只预测一帧。仅训练集额外读取第二帧真值，当前步长下窗口数不变。

1. 以 13 帧观测为条件，用 +5 分钟真值计算速度 MSE 和 AP。
2. 用当前网络从独立高斯噪声出发，只根据观测做 `sample_steps` 次 Euler 积分，得到 +5 分钟预报。此段不记录梯度。第 1 步的带噪输入含有真值，不能用于生成回填帧。
3. 去掉最早的观测，追加生成帧，重新编码这 13 帧。为 +10 分钟真值独立采样噪声和流时间，计算第二次速度 MSE。两次监督更新同一套参数，第二次的梯度不穿过生成过程。

Lightning CSV 记录各项原值。实验初值为 `train_loss = train_fm_loss + 0.05 * train_ap_loss + 0.25 * train_rollout_loss`。`model_args.fourier_ap_weight` 和 `model_args.rollout_weight` 缺省均为零，可分别关闭。`val_loss` 仍为 EMA 单步速度 MSE。比较长时效预报时，另用 `eval.py` 跑 12 帧滚动评估。

使用此实验时，把下方的 `MET_CONFIG` 设为 `configs/met_sevir_768_ap_rollout.yaml` 或其本地副本，核对数据路径与独立输出目录。两步训练对两次监督前向启用激活重计算，仍有额外开销，先执行 `check` 和 `probe`。新配置从新目录开始训练，不能直接恢复基线的 H20 断点。

## 运行

以下命令在 Linux 单机、仓库根目录执行。使用[数据准备指南](h20_sevir.md)中的依赖版本和验收生成的配置。若已有兼容环境及完整缓存，可以直接激活环境，设置 `MET_CONFIG` 指向按模板填写的本地配置。路径相对 YAML 解析。训练入口固定检查上述模型规模、数据划分和保存策略。

```bash
export SEVIR_BASE="${SEVIR_BASE:-$PWD/.sevir}"
source "$SEVIR_BASE/env/met-sevir/bin/activate"
export MET_CONFIG="$SEVIR_BASE/result/configs/met_sevir_768_h20.yaml"
bash scripts/h20/run768.sh check
```

`check` 在 CPU 上抽样检查数据、模型规模、AE 文件和可用断点。新任务使用空输出目录。请将 `CUDA_VISIBLE_DEVICES` 设为调度器分配的设备列表，再依次运行下列命令。若集群已设置此变量，沿用其值即可。

```bash
bash scripts/h20/run768.sh probe
bash scripts/h20/run768.sh start
```

- `probe` 在单独目录运行 3 次更新和 408 个验证窗口，不保存正式断点。双卡和四卡的预检要求单进程显存占比超过 80%，优先按进程实际占用计算，无法查询时使用 PyTorch 峰值预留显存。不同硬件需重新评估批量和显存。
- `start` 在前台训练，建议在任务调度器或 tmux 中启动。启动脚本对当前输出目录加锁，避免两个进程同时写入。每个进程默认使用 8 个数据加载工作进程，可按 CPU 和内存资源调整 `num_workers`。
- 每轮结束后在 `events.jsonl` 记录汇总值，Lightning 另存分段 CSV。预检记录与正式记录分开存放。

## 暂停、换卡和恢复

在另一个已激活环境的终端使用同一个 `MET_CONFIG`。

```bash
bash scripts/h20/run768.sh status
bash scripts/h20/run768.sh pause
```

等待本轮验证和断点保存完成、原进程退出。重新分配 2、4、6 或 8 张卡后，用同一配置再次执行 `start`。脚本从最近有效轮次恢复，包括模型、EMA、AdamW 状态、训练进度和早停计数。意外中断后，未写入断点的轮次可能重跑。

| 文件 | 保存规则 |
|---|---|
| `checkpoints/best.ckpt` | 验证损失严格低于历史最低值时更新 |
| `checkpoints/last.ckpt` | 每 2 轮滚动更新，主动暂停、早停或到达上限时也保存 |
| `checkpoints/epoch_100.ckpt`、`epoch_200.ckpt`、`epoch_300.ckpt` | 基线训练到达对应轮次时独立保留，随机 Rollout 的里程碑见上文 |

临时断点回读校验通过后再原子替换目标文件。恢复会检查配置、轮次与状态是否匹配，发现损坏会中止。仅使用自己信任的运行目录和断点。基线训练最多 300 轮，验证损失连续 32 轮未创新低则早停。

## 评估与进度

用最佳断点执行原仓库的滚动预报评估。下面的命令从当前配置中定位输出目录。

```bash
RUN_DIR=$(python -c 'import os; from met_lfm.config import load_config; print(load_config(os.environ["MET_CONFIG"])["train_args"]["output_dir"])')
python eval.py --config "$MET_CONFIG" --checkpoint "$RUN_DIR/checkpoints/best.ckpt"
```

完整测试集上的 CSI、FSS、CRPS 等另行评估。基线训练快照只反映单步损失和耗时，更新方法见[指标说明](../metrics/README.md)。
