# ChaosBench · SEVIR 降水临近预报

**Persistent Swin-MeT W3S6（6→12）** 的 [基线与重训方案](docs/in6_baselines.md) 覆盖 ConvLSTM（2015）、SimVP v1 和 Earthformer。以下 13 帧历史的实验使用另一套输入协议。

给定 13 帧历史雷达观测，预测未来 5–60 分钟、间隔 5 分钟的 VIL 序列。MeT 逐帧生成，Looped-DiT 支持逐帧生成和 12 帧联合生成。

| 速度骨干 | 历史信息如何参与预测 | 配置 |
| --- | --- | --- |
| [Looped-DiT](met_lfm/looped_dit.py) | 历史和带噪目标通过双流联合注意力交互，两个核心块共享权重、循环四轮 | [looped_dit_sevir.yaml](configs/looped_dit_sevir.yaml) |
| [MeT](met_lfm/model.py)（默认） | 对各帧使用相同的 ViT 空间块，在第 2、4 层插入 PreLN-GRU，逐位置维护历史状态 | [met_sevir.yaml](configs/met_sevir.yaml) |

两种模型共用 FlowCast AE、latent 归一化、条件流匹配（CFM）和评估指标。训练读取预计算的 VIL latent。评估读取原始 VIL，由冻结的 AE 编码历史观测、解码预测帧。

## Looped-DiT 雷达预报

### 快速开始

先按[环境与数据](#环境与数据)准备数据。示例配置从 `.sevir/result/sevir-data-zarr` 读取 `vil_latent` 和 `vil`，评估还需要 `.sevir/model/flowcast/ae_early_stopping_model.pt`。如需使用其他路径，可将配置复制为 `configs/looped_dit_sevir.local.yaml`，修改 `data_args.zarr_root`、`data_args.latent_store` 和 `model_args.vae_checkpoint_path`，并在以下命令中换用该文件。

```bash
python train.py --config configs/looped_dit_sevir.yaml
python eval.py --config configs/looped_dit_sevir.yaml --checkpoint runs/looped_dit_sevir/checkpoints/last.ckpt
```

`last.ckpt` 是最近保存的 checkpoint。若要评估验证集速度 MSE 最低的权重，使用同目录下以 epoch、step 和 val_loss 命名的文件。默认评估结果写入 `outputs/looped_dit_sevir/metrics.json`。

### 单卡 H100 · 逐帧与整段生成

`data_args.out_frames` 决定一次积分生成的帧数。`eval_args.rollout` 决定评估的总预报帧数。下列两种 Looped-DiT 均取过去 13 帧，预测未来一小时，使用 4 轮共享核心、XSA、深监督和 EMA。

| 生成方式 | 可训练参数 | 目标输入 | 每个集合成员的速度求值次数（10 步 Euler） |
|---|---:|---|---:|
| [逐帧对照](configs/looped_dit_sevir_6m_k4_h100.yaml) | 6,033,232 | 每次 1 帧，更新历史后继续 | 120 |
| [联合预测](configs/looped_dit_sevir_6m_k4_seq12_h100.yaml) | 6,114,304 | 一次联合生成 12 帧 | 10 |

联合模型将 12 帧带噪 latent 按时效排成 48 个通道。每个 2×2 目标 patch 有 192 个值，投影后仍为 192 维。历史与目标各有 576 个空间 token。每个样本共享一个流时间，12 帧分别采样噪声。四个监督出口都预测 `[B,12,4,48,48]` 的整段速度。推理时只读末轮，每个 Euler 步同步更新所有时效。请求超过 12 帧时按整段更新历史，末段按需截取。

逐帧与联合模型的目标嵌入和速度头形状不同，不能互用权重。下面的 13→12 基线和暴露组训练 Job 都从各自原目录的最佳 checkpoint 续训至**总计 300 轮**。提交前保留服务器上的 `runs/`，确认同组旧任务已停止。每组 `checkpoints/` 需有且仅有一个以轮次、步数和验证损失命名的权重。启动时会打印恢复路径，找不到唯一权重时直接退出。Job 将选中的权重复制到 `checkpoints/resume/` 再恢复，保留续训起点。这样刷新最佳记录时，`checkpoints/` 顶层仍只有一份最佳权重。两组每轮单独更新 `last.ckpt`，供恢复训练使用。首次从头训练可用 `python train.py --config <训练配置路径>`。

```bash
kubectl create -f configs/k8s_looped_dit_sevir_6m_k4_seq12_1gpu.yaml
kubectl -n qihou-namespace logs -f job/train-looped-dit-sevir-6m-k4-seq12-1gpu-r300

# 确认训练完成后执行
kubectl create -f configs/k8s_eval_looped_dit_sevir_6m_k4_seq12_1gpu.yaml
kubectl -n qihou-namespace logs -f job/eval-looped-dit-sevir-6m-k4-seq12-test200-1gpu
```

单卡 H100 训练 Job 会将终端输出和错误追加到共享目录下的 `console.log`，保留 Lightning 的 `logs/version_N/metrics.csv`。新提交的任务可在服务器的仓库根目录用以下命令查看。日志中的 `epoch` 和 `step` 与 CSV 一致，从 0 开始。断点续训后请查看最新的 `version_N`。

```bash
# 13→12 联合预测。查看 13→1 对照时，将目录名中的 _seq12 去掉。
tail -n 20 -F runs/looped_dit_sevir_6m_k4_seq12_h100/console.log
```

训练保存到 `runs/looped_dit_sevir_6m_k4_seq12_h100/`。13→12 基线的独立评估 Job 按最低验证损失选取 checkpoint，使用其 EMA 权重，评估 `test` 前 200 个有效事件，与下方配对 Job 使用相同的窗口。结果写入 `outputs/looped_dit_sevir_6m_k4_seq12_h100/test200/metrics.json`。与逐帧模型比较时，需统一评估窗口、种子、批量、4 个集合成员和预报时效，再按 CSI-M、强回波 CSI、FSS、CRPS 和每窗口耗时比较。两者的训练窗口数和监督时效不同，`val_loss` 仅用于各自选点。

### 13→12 数据泄漏对照

[暴露组](configs/looped_dit_sevir_6m_k4_seq12_exposed_h100.yaml)启用 `data_args.include_val_test_in_train: true`。每轮从三个划分合并的 latent 窗口中无放回随机抽取与原 train 等量的窗口，下一轮重新抽样。基线和暴露组的每轮样本数、批次大小和更新步数一致。原 val 仍单独计算验证损失，像素评估保留原始日期划分和缺测筛选。

将 `train.py`、`eval.py`、`met_lfm/comparison.py` 和 `configs/` 中对应的两组 `*seq12*` 配置一起上传。暴露组和基线组使用各自的训练配置、日志和权重目录。

```bash
kubectl create -f configs/k8s_looped_dit_sevir_6m_k4_seq12_exposed_1gpu.yaml
kubectl -n qihou-namespace logs -f job/train-looped-dit-sevir-6m-k4-seq12-exposed-1gpu-r300

# 两组训练完成后，提交一次配对评估，各自按最低 val_loss 选取权重
kubectl create -f configs/k8s_eval_looped_dit_sevir_6m_k4_seq12_exposed_1gpu.yaml
kubectl -n qihou-namespace logs -f job/eval-looped-dit-sevir-6m-k4-seq12-exposed-best-test200-1gpu
```

配对 Job 仅读取 `test` 按时间排序的前 200 个有效事件的全部窗口，与仓库 FlowCast 的事件范围一致。当前为 804 个窗口，batch size 8 时共 101 批。Job 在 Pod 内为第一份评估配置设置 `eval_args.limit_events: 200`，共享 YAML 保持不变。

配对评估使用两组各自 `val_loss` 最低的 checkpoint 中的 EMA 权重。每组只读取 `checkpoints/` 顶层唯一的带编号文件，忽略 `last.ckpt` 和 `resume/`。两组的最佳 epoch 和训练步数可以不同，报告分别记录。暴露组的验证集参与了训练和选点。两组共享同一批数据和相同的集合噪声。结果写到 `outputs/looped_dit_sevir_6m_k4_seq12_exposed_h100/test200_best/comparison.md` 和同目录的 `comparison.json`。差值为暴露组减基线。CSI-M 和 FSS 的正差值、MSE 和 CRPS 的负差值表示得分改善。**暴露组成绩仅用于数据泄漏诊断，不能作为独立测试集的泛化成绩。**

### 双流与共享核心

```mermaid
flowchart TB
    H["13 帧历史 latent<br/>按时间合并成 52 通道"] --> HE["2×2 分块 · 历史预编码 × 2"]
    X["带噪目标 latent<br/>单帧 4 通道或整段 48 通道"] --> XE["2×2 分块 · 加入流时间 t"]
    HE --> P["前置双流块 × 2"]
    XE --> P
    P --> C["共享核心 A → B<br/>联合注意力 + XSA"]
    C -->|"两路隐状态进入下一轮，共 4 轮"| C
    C -->|"训练每轮读出，推理只读末轮"| D["后置双流块 × 2"]
    D --> V["目标流 → 速度头<br/>还原为 T × 4 × 48 × 48"]
```

两路特征分别有 576 个 192 维 token。每个双流块将它们拼成长度 1,152 的序列，用 2D RoPE 和 6 头联合注意力交互，再分别更新。只有共享核心启用 XSA，去除注意力输出中与当前 token 自身 value 向量平行的分量。

- **共享权重**　`loop_split: [2, 2, 2]` 指前置、核心和后置的双流块数。核心 A 和 B 各有独立参数，四轮重复使用同一对 A、B。推理每次速度求值共执行 12 个双流块，另有两层历史预编码，每个预报块只计算一次。
- **深监督**　训练时每一轮的隐状态都经过同一组后置块和速度头。四个出口预测同一个速度目标 `target - noise`。损失为末轮 MSE 加前三轮 MSE 的均值。下一轮直接接收双流隐状态，速度预测只用于读出。关闭 `deep_supervision`、只循环一次或进行验证时，仅计算末轮 MSE。
- **预报时效**　`--loops` 控制一次速度求值中的核心循环次数，`--steps` 控制每个预报块的 Euler 积分步数，`--rollout` 控制生成的未来帧数。默认依次为 4、10、12。

用同一份权重将核心减至两轮，保持 10 步 Euler 和 12 帧滚动，结果另存以便对比。

```bash
python eval.py --config configs/looped_dit_sevir.yaml --checkpoint runs/looped_dit_sevir/checkpoints/last.ckpt --loops 2 --steps 10 --rollout 12 --output-dir outputs/looped_dit_k2_s10
```

[雷达适配代码](met_lfm/looped_dit.py) 基于 [OpenSenseNova/Looped-DiT](https://github.com/OpenSenseNova/Looped-DiT/tree/18ad35c0e35857fd3de8ba2fa8be8e0ac27eb341)，保留[上游 MIT 许可](met_lfm/Looped-DiT.LICENSE)。历史雷达流替代文本条件，目标流直接预测 latent 速度，需在 SEVIR 上训练。上游文生图权重与此结构不兼容。

相关论文 · [Looped Diffusion Transformer](https://arxiv.org/abs/2609.40305) · [MeT §3](https://arxiv.org/html/2611.37432v1#S3) · [FlowCast](https://arxiv.org/abs/2511.09731)

## 在 SEVIR 验证集比较 MeT 和 Looped-DiT

训练日志中的 `val_loss` 是目标预报块的潜空间速度 MSE。`eval.py` 读取原始 `vil`，以 13 帧历史生成未来 12 帧，再与同一窗口的真实 VIL 比较。各模型的 `out_frames` 须与训练时一致。

### 同时评估两份权重

从仓库根目录运行。前一组配置和权重属于 MeT，后一组属于 Looped-DiT。示例对应仓库自带的小模型，评估大模型时换成各自的训练 YAML 和对应 checkpoint。

```bash
python eval.py --split val \
  --config configs/met_sevir.yaml --checkpoint runs/met_sevir/checkpoints/last.ckpt \
  --compare-config configs/looped_dit_sevir.yaml --compare-checkpoint runs/looped_dit_sevir/checkpoints/last.ckpt \
  --rollout 12 --members 4 --steps 10 --seed 42
```

- 首次可加 `--limit-samples 2` 检查流程。它按时间顺序取前两个窗口，可能来自同一事件。正式比较时去掉该参数。双模型共用第一份 YAML 的 `eval_args.limit_events`，示例中的 `met_sevir.yaml` 只取前 200 个验证事件。评估完整验证集时将其设为 `null`。默认验证期为 2019 年 1 月 1 日至 5 月 31 日。按完整原始数据、1% 缺失率上限和默认步长，本机验证集有 3,070 个事件、10,910 个窗口。
- 两份配置应指向相同的 VIL 数据、事件信息、FlowCast AE 和归一化统计量，并使用相同的 EMA 设置。程序每批只编码一次历史，两模型按相同的种子生成配对噪声，各自滚动预测。采样参数、批量和设备以命令行及第一份 YAML 为准。`--loops` 仅改变 Looped-DiT 的循环次数。
- 服务器上的 MeT-768 可用其训练 YAML 和 `checkpoints/best.ckpt`。251M Looped-DiT 用正式训练时保存的 `formal_4gpu.local.yaml` 和 `checkpoints/` 中按验证损失选出的文件。两边尽量使用相同选点规则。`last.ckpt` 表示最近保存的一轮。
- 默认双模型使用验证集，输出到 MeT 评估目录同级的 `compare_val/<时间戳>/`。显式指定 `--output-dir` 时直接写入该目录。报告给出总体 CSI-M、16×16 池化 CSI-M、POD、FAR、HSS、FSS、MSE、CRPS，以及各阈值 CSI 和 5–60 分钟的逐时效表现。

| 文件 | 内容 |
|---|---|
| `comparison.md` | 中文对比表，差值为 Looped-DiT 减 MeT |
| `comparison.json` | 评估参数、权重路径、两模型得分和差值。未定义的指标及其差值写为 `null` |
| `met/metrics.json`、`looped_dit/metrics.json` | 各模型的完整逐时效、逐阈值和逐尺度指标 |

### 只评估一个模型

在现有单模型命令后加 `--split val` 即可。省略 `--split` 时，单模型沿用 YAML 的划分，仓库模板默认为 `test`。用命令行从测试集切换到验证集时，默认将结果写入原评估目录下的 `val/metrics.json`。

```bash
python eval.py --split val --config configs/met_sevir.yaml --checkpoint runs/met_sevir/checkpoints/last.ckpt
python eval.py --split val --config configs/looped_dit_sevir.yaml --checkpoint runs/looped_dit_sevir/checkpoints/last.ckpt
```

## MeT-768 训练进度

[**查看最新训练进度**](https://github.com/panqyu/chaosbench_precipitation_met/tree/met-progress#readme) · [逐轮指标 CSV](https://github.com/panqyu/chaosbench_precipitation_met/blob/met-progress/metrics.csv) · [训练配置](configs/met_sevir_768.yaml) · [运行指南](docs/met_training.md)

[![MeT 训练与验证损失](https://raw.githubusercontent.com/panqyu/chaosbench_precipitation_met/met-progress/loss_curves.png)](https://github.com/panqyu/chaosbench_precipitation_met/tree/met-progress#readme)

<details>
<summary>环境、数据准备与 MeT 运行指南</summary>

## 环境与数据

使用 Python 3.10 或更高版本。GPU 训练使用带 CUDA 的 PyTorch。现有兼容环境可直接运行。新环境在安装 PyTorch 后执行 `python -m pip install -r requirements.txt`。

编辑所选模型配置中的 `data_args.zarr_root`、`data_args.latent_store` 和 `model_args.vae_checkpoint_path`。配置的相对路径以 YAML 文件所在目录为基准。项目带有现有的事件时间戳、VIL 缺失率和 FlowCast latent 统计量。

```text
zarr_root/
├── vil/{storm,random}/{data.zarr,ids.zarr}
└── <latent_store>/{storm,random}/{data.zarr,ids.zarr}
```

原始 VIL 事件形状为 `[384,384,49]`，预计算 latent 事件形状为 `[49,4,48,48]`。模板从 `vil_latent` 读取完整缓存。AE 使用 FlowCast 的 VIL checkpoint。

### 在服务器上从 HDF5 恢复训练数据

Ubuntu 22.04 的 8 卡 H20 服务器请使用 [环境安装、并行转换与验收指南](docs/h20_sevir.md)。配套脚本为 `scripts/transfer/h20.sh`，默认使用仓库内已忽略的 `.sevir/` 目录，可通过 `SEVIR_BASE` 指定存储位置。

从仓库根目录运行以下命令。将三个路径替换为服务器上的实际位置。HDF5 根目录下应保留 `vil/<年份>/*.h5` 的原始层级。

```bash
BASE="${SEVIR_BASE:-$PWD/.sevir}"
SEVIR_H5="$BASE/data/sevir-data"
SEVIR_ZARR="$BASE/result/sevir-data-zarr"
FLOWCAST_AE="$BASE/model/flowcast/ae_early_stopping_model.pt"

python scripts/transfer/h5_to_zarr.py --data-root "$SEVIR_H5" --output-root "$SEVIR_ZARR"
python scripts/transfer/precompute_latents.py --zarr-root "$SEVIR_ZARR" --ae-ckpt "$FLOWCAST_AE" --device cuda
```

第一条命令写出 `vil/{storm,random}`，供评估读取。第二条写出 `vil_latent/{storm,random}`，供训练读取，默认保留完整 VIL 事件。如果希望训练缓存也按示例配置中的 1% 缺失率筛选，在第二条命令加 `--vil-missing-threshold 0.01`。训练时将 `data_args.zarr_root` 指向 `SEVIR_ZARR`，将 `data_args.latent_store` 设为 `vil_latent`，并把 `model_args.vae_checkpoint_path` 指向同一份 AE 权重。

小样验证可用单独的输出根目录，并给两个脚本加 `--event-types storm --limit-events 2`。两个脚本都按事件类别完成后再发布，同名输出已存在时会报错。如果已完成 `storm`，可指定 `--event-types random` 继续。

## MeT 训练

```powershell
python train.py --config configs/met_sevir.yaml
```

日志和 checkpoint 写入 `runs/met_sevir/`。训练阶段通过验证集单步 velocity MSE 选点，`checkpoints/last.ckpt` 可用于恢复。使用 `--resume-from-checkpoint` 传入完整 checkpoint。

## MeT 评估

```powershell
python eval.py --config configs/met_sevir.yaml --checkpoint runs/met_sevir/checkpoints/last.ckpt
```

`configs/met_sevir.yaml` 默认按时间取测试集前 200 个事件的全部窗口，与 FlowCast 默认评估对齐（当前数据共 804 个窗口）。将 `eval_args.limit_events` 设为 `null` 或省略该项可评估整个划分。`--limit-samples` 在事件筛选后进一步限制窗口数。

默认每个样本生成 4 个独立成员。每个成员逐帧滚动 12 步，每帧使用 10 个 Euler 步。结果写入 `outputs/met_sevir/metrics.json`，包含逐时效 CSI、16 池化 CSI、POD、FAR、HSS、FSS、MSE 和高斯 CRPS。用于跨运行比较时固定数据窗口、Euler 步数、成员数和随机种子。

## 冒烟验证

```powershell
python -m unittest discover -s tests -v
python train.py --config configs/met_sevir.yaml --batch-size 1 --num-workers 0 --max-steps 1 --limit-train-batches 1 --limit-val-batches 1 --output-dir runs/smoke
python eval.py --config configs/met_sevir.yaml --checkpoint runs/smoke/checkpoints/last.ckpt --limit-samples 1 --steps 1 --members 2 --output-dir outputs/smoke
```

以上用一个训练 batch 和一个测试窗口验证入口、权重与 12 帧预报。正式实验使用完整的数据与采样预算。

</details>
