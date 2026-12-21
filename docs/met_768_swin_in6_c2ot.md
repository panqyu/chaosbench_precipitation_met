# Pure Swin-MeT 单步预测的 C²OT 对照实验

本实验比较独立噪声配对与带历史条件约束的最优输运。模型读取最近 6 帧 SEVIR VIL latent，预测 1 帧。训练采用 18 层、宽度 768、8×8 固定窗口、交替平移 4 格的 Pure Swin-MeT。两组使用同一份训练数据、初始化种子 42、`fm_sigma=0.01` 和验证标准，分别用最低 EMA 验证速度 MSE 选择 `best.ckpt`。

## 配对规则

[Cheng 等，ICCV 2025，式 (10) 和 (12)](https://openaccess.thecvf.com/content/ICCV2025/papers/Cheng_The_Curse_of_Conditions_Analyzing_and_Improving_Optimal_Transport_for_ICCV_2025_paper.pdf) 提出对连续条件加入余弦距离惩罚。本实验以展平的 6 帧归一化历史 latent 为条件 \(h_i\)，用下一帧 latent \(y_i\) 匹配批内高斯噪声 \(\epsilon_j\)。行固定历史和目标，列对应带原始历史标签的噪声。

$$
C_{ij}=\|y_i-\epsilon_j\|_2^2 + 576\left(1-\cos(h_i,h_j)\right).
$$

[实现](../met_lfm/model.py) 使用 FP32 构造代价，SciPy 求一对一最小代价指派。第一项是所有空间位置及通道的平方差之和。固定权重 576 来自先前配对诊断，尚未按预报指标寻优。省略 `model_args.c2ot_weight` 或设为 0 会完全关闭匹配。单卡完整微批包含 25 或 26 个窗口，双卡各累积 8 次后共 408 个窗口。匹配范围只覆盖当前卡的一次微批，尾批使用实际样本数。

只有受监督的训练帧参与匹配。额外路径扰动保持独立，构造插值和速度目标时共用同一份配对噪声。验证、滚动生成、正式推理均从独立高斯噪声开始。连续条件下的余弦惩罚只能缓解噪声与历史的相关性，不能保证完全独立。

## 2026-12-20 本地短跑

**本次没有观察到 C²OT 提升。** 两组均处于训练初期，CSI-160、181、219 全为 0。这组数据不足以判断收敛后的强降水预报能力，也没有覆盖 60 分钟滚动预报。

| 指标 | 独立配对 | C²OT | C²OT 减独立配对 |
|---|---:|---:|---:|
| 验证速度 MSE ↓ | 1.108798 | 1.115190 | +0.006391 |
| CSI-M ↑ | 0.072138 | 0.071295 | -0.000842 |
| 16×16 池化 CSI-M ↑ | 0.116405 | 0.115134 | -0.001271 |
| FSS ↑ | 0.134712 | 0.133282 | -0.001430 |
| CRPS / 255 ↓ | 0.072371 | 0.072717 | +0.000346 |
| VIL MSE ↓ | 1306.223685 | 1316.851634 | +10.627949 |

- 本地 RTX 5060 单卡，PyTorch 2.10.0，BF16 混合精度，完整 133,968,912 个可训练参数。两组均从相同初始权重开始，初始种子 42，复用相同的 408 个训练窗口、噪声池、插值时间和额外路径扰动。取 `WindowBatches` 的双卡布局中 rank 0 的前 16 个微批。先在完整微批内配对，再每 3 个样本分块反向传播并按样本数加权。每个微批更新一次，共 16 次 AdamW 更新。正式双卡训练则每 408 个窗口更新一次。
- 两组都用第 16 步的在线权重，不用 EMA。验证窗口按种子 456 打乱，按事件类型、ID 和起始帧对齐预计算 latent 与原始 VIL。在 96 个验证窗口上用独立噪声计算速度 MSE，对其中前 32 个窗口预报未来 5 分钟。输入使用预计算历史 latent，每次 10 步 Euler，4 个成员使用种子 42–45，经冻结的 FlowCast AE 解码后与原始 VIL 对比。
- 此次仅使用一个初始化种子和验证集小样本。完整效果需由下方的双卡训练及配对评估检验。正式报告中的 CRPS 为原始 VIL 单位，与上表相比需除以 255。

## 集群运行

在服务器的 `/workspace/share/code/precipitation/chaosbench_precipitation_met` 仓库根目录运行。保留现有 `runs/`，同步本次变更的 `met_lfm/model.py`、`met_lfm/comparison.py`、`eval.py`、`requirements.txt` 和三份包含 `c2ot` 的 YAML。训练沿用 `scripts/h20/run768.sh`，容器需要 SciPy。

1. 提交 [2×H100 训练 Job](../configs/k8s_met_sevir_768_swin_in6_c2ot_h100_2gpu.yaml)。[模型配置](../configs/met_sevir_768_swin_in6_c2ot_h100_2gpu.yaml) 首次从头训练，最多 300 轮，早停耐心 32 轮。中断后使用同一 Job 和实验目录恢复。基线目录保持独立。

```bash
kubectl create -f configs/k8s_met_sevir_768_swin_in6_c2ot_h100_2gpu.yaml
kubectl -n qihou-namespace logs -f job/met-sevir-768-swin-in6-c2ot-h100-2gpu
```

2. 等两组训练结束并确认以下两个文件就绪，再提交 [单卡 Test200 对照 Job](../configs/k8s_eval_met_sevir_768_swin_in6_c2ot_h100_1gpu.yaml)。

```text
runs/met_sevir_768_swin_in6_h100_2gpu/checkpoints/best.ckpt
runs/met_sevir_768_swin_in6_c2ot_h100_2gpu/checkpoints/best.ckpt
```

```bash
kubectl create -f configs/k8s_eval_met_sevir_768_swin_in6_c2ot_h100_1gpu.yaml
kubectl -n qihou-namespace logs -f job/eval-met-sevir-768-swin-in6-c2ot-h100-1gpu
```

作业复用[原始单步模型的评估协议](../configs/eval_met_sevir_768_swin_in6_h100_1gpu.yaml)。从 test 按时间取前 200 个有效事件，历史起点偏移 7 帧。两组共享相同的原始 VIL 窗口、AE 编码结果和种子 42 起的 4 组集合噪声。每帧 10 步 Euler，共滚动 12 帧。结果在 `outputs/met_sevir_768_swin_in6_c2ot_h100_2gpu/test200_vs_baseline/` 下，包含 `comparison.md`、`comparison.json` 和逐组的 `metrics.json`。差值均为 C²OT 减基线，CSI-M、CSI-219 和 FSS 越高越好，CRPS 和 MSE 越低越好。
