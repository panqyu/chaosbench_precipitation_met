# MeT · SEVIR 降水临近预报

[**查看最新训练进度**](https://github.com/panqyu/chaosbench_precipitation_met/tree/met-progress#readme) · [逐轮指标 CSV](https://github.com/panqyu/chaosbench_precipitation_met/blob/met-progress/metrics.csv) · [训练配置](configs/met_sevir_768.yaml) · [运行指南](docs/met_training.md)

[![MeT 训练与验证损失](https://raw.githubusercontent.com/panqyu/chaosbench_precipitation_met/met-progress/loss_curves.png)](https://github.com/panqyu/chaosbench_precipitation_met/tree/met-progress#readme)

<details>
<summary>基础模型、数据准备与评估</summary>

在 SEVIR VIL 上训练独立的 MeT 速度骨干。默认使用 13 帧历史 latent 生成下一帧，推理时连续滚动 12 次，得到 5–60 分钟的集合预报。

- 每帧使用同一组 ViT 空间块。默认在第 2、4 层插入 PreLN-GRU，每个插入深度和 patch 位置有自己的状态。
- 每个预报步编码最近 13 帧一次，在该帧的各 Euler 求值中复用状态。完成采样后，将该成员生成的归一化 latent 加入滑窗。
- 训练使用预计算的 FlowCast AE latent。评估使用原始 VIL 作为真值，并使用冻结 AE 做观测编码和预报解码。

[MeT 论文 §3](https://arxiv.org/html/2611.37432v1#S3)

## 环境与数据

使用 Python 3.10 或更高版本。GPU 训练使用带 CUDA 的 PyTorch。现有兼容环境可直接运行。新环境在安装 PyTorch 后执行 `python -m pip install -r requirements.txt`。

编辑 [configs/met_sevir.yaml](configs/met_sevir.yaml) 中的 `data_args.zarr_root`、`data_args.latent_store` 和 `model_args.vae_checkpoint_path`。配置的相对路径以 YAML 文件所在目录为基准。项目带有现有的事件时间戳、VIL 缺失率和 FlowCast latent 统计量。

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

## 训练

```powershell
python train.py --config configs/met_sevir.yaml
```

日志和 checkpoint 写入 `runs/met_sevir/`。训练阶段通过验证集单步 velocity MSE 选点，`checkpoints/last.ckpt` 可用于恢复。使用 `--resume-from-checkpoint` 传入完整 checkpoint。

## 评估

```powershell
python eval.py --config configs/met_sevir.yaml --checkpoint runs/met_sevir/checkpoints/last.ckpt
```

默认每个样本生成 4 个独立成员。每个成员逐帧滚动 12 步，每帧使用 10 个 Euler 步。结果写入 `outputs/met_sevir/metrics.json`，包含逐时效 CSI、16 池化 CSI、POD、FAR、HSS、FSS、MSE 和高斯 CRPS。用于跨运行比较时固定数据窗口、Euler 步数、成员数和随机种子。

## 冒烟验证

```powershell
python -m unittest discover -s tests -v
python train.py --config configs/met_sevir.yaml --batch-size 1 --num-workers 0 --max-steps 1 --limit-train-batches 1 --limit-val-batches 1 --output-dir runs/smoke
python eval.py --config configs/met_sevir.yaml --checkpoint runs/smoke/checkpoints/last.ckpt --limit-samples 1 --steps 1 --members 2 --output-dir outputs/smoke
```

以上用一个训练 batch 和一个测试窗口验证入口、权重与 12 步滚动。正式实验使用完整的数据与采样预算。

</details>
