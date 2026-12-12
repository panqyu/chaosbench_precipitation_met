# Ubuntu 22.04 · 8 卡 H20 的 MeT-SEVIR 部署与数据转换

目标是从 SEVIR 的 VIL HDF5 生成评估用的像素 Zarr 和训练用的 FlowCast latent Zarr。首次联网安装后可离线转换。脚本只处理 VIL，不改原始 HDF5，不启动正式训练。

## 1. 登录后确认路径和设备

从仓库根目录执行以下命令。默认在已忽略的 `.sevir/` 目录存放数据、环境和输出。若数据在其他位置，先将 `SEVIR_BASE` 设为对应的绝对路径。使用容器时确认挂载与可见设备。

```bash
export SEVIR_BASE="${SEVIR_BASE:-$PWD/.sevir}"
BASE="$SEVIR_BASE"
test -f scripts/transfer/h20.sh
nvidia-smi
python3 --version
df -h "$BASE/data"
find "$BASE/data/sevir-data/vil" -mindepth 2 -maxdepth 2 -name '*.h5' | sort
```

参考数据包含 2017–2019 年的 6 份 `STORMEVENTS` 和 8 份 `RANDOMEVENTS` 文件。若服务器路径为 `sevir-data/data/vil`，先把 `vil` 目录的挂载位置对齐到 `sevir-data/vil`。实际可用空间以 `df` 为准。已有 HDF5 时，建议另留约 220 GiB 给转换、环境和临时文件，长期训练空间另计。VIL 和 FP32 latent 分别约 137.23 GiB 和 34.31 GiB，均按未压缩数组估算。

| 用途 | 相对于 `$SEVIR_BASE` 的路径 |
|---|---|
| Python 虚拟环境 | `env/met-sevir/` |
| HDF5 输入 | `data/sevir-data/vil/<年份>/*.h5` |
| 像素与训练缓存 | `result/sevir-data-zarr/{vil,vil_latent}/{storm,random}/{data.zarr,ids.zarr}` |
| FlowCast AE 权重 | `model/flowcast/ae_early_stopping_model.pt` |
| 验收后生成的 Linux 配置 | `result/configs/met_sevir_h20.yaml` 和 `result/configs/met_sevir_768_h20.yaml` |
| 训练 checkpoint 与 CSV | `result/runs/met_sevir/checkpoints/` 和 `result/runs/met_sevir/logs/version_*/` |
| 评估结果 | `result/outputs/met_sevir/metrics.json` |

## 2. 联网安装环境

环境名为 **met-sevir**，用 Ubuntu 的 `python3 -m venv` 创建。建议 Python 3.10 或 3.11。系统若缺少 venv、curl 或 tmux，有管理员权限时可执行 `sudo apt-get update && sudo apt-get install -y python3-venv curl tmux`。驱动由服务器提供，脚本不修改驱动。

```bash
bash scripts/transfer/h20.sh setup
```

脚本安装 [PyTorch 2.10.0 的 CUDA 12.8 版本](https://pytorch.org/get-started/previous-versions/)、Lightning 2.6.5、Diffusers 0.39.0、Zarr 2.18.3 和项目依赖，运行单元测试，在各卡执行 CUDA 运算，并保存 `env/met-sevir/installed.txt`。如 CUDA 初始化失败，先核对可见设备和 [NVIDIA 驱动兼容性](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html)。

若缺少权重，脚本从 [FlowCast 官方权重库的 Autoencoder 目录](https://huggingface.co/b-rbmp/flowcast-cfm-sevir) 下载文件并核验 SHA-256。若服务器不能访问 Hugging Face，可事先把本地 `model/flowcast/ae_early_stopping_model.pt` 上传到表中对应位置。已存在的文件不会被覆盖。校验值为 `88aa0572774211ccb2ffe89ade5ba7a7a664b62154156705c9abf52dd213133a`。

## 3. 小样本通过后再全量转换

```bash
bash scripts/transfer/h20.sh smoke
```

先用 16 条 storm 验证完整链路，每张 GPU 处理 2 条。看到 `checks passed` 后再继续。结果单独保存在打印出的 `result/met-smoke.*` 目录，保留供检查。前 16 条数据通常没有验证集，不能据此检查完整训练。

耗时任务建议在 `tmux new -s met-sevir` 中执行下列命令。断开时按 `Ctrl+B` 再按 `D`，用 `tmux attach -t met-sevir` 返回。

```bash
export SEVIR_BASE="${SEVIR_BASE:-$PWD/.sevir}"
BASE="$SEVIR_BASE"
mkdir -p "$BASE/result/logs"
set -o pipefail
bash scripts/transfer/h20.sh convert 2>&1 | tee "$BASE/result/logs/sevir-$(date +%Y%m%d-%H%M%S).log"
```

- 先按仓库时间戳核对 HDF5 的事件 ID 覆盖范围。CPU 使用 12 个进程，每批读取 16 条事件，每个进程使用 2 个 Blosc 压缩线程。每条记录独占一个数据块，主进程按原始顺序写 ID。保留 120 条重复的 random 记录，避免改变训练读取时同 ID 取最后一条的行为。
- 随后每张 GPU 独立加载同一份 AE，处理互不重叠的连续区间。每次编码一个事件的 49 帧，后台预读下一个事件。卡间无需交换特征。VIL 的 255 像素置零，除以 255 后按 FP32 编码，保存后验众数。训练读取时再做标准化。
- 默认沿用完整训练缓存，像素评估沿用 YAML 的 1% 缺失率阈值。latent 读取不会再按阈值筛选。若研究方案要求训练也筛选，须另建缓存并在底层编码命令中指定 `--vil-missing-threshold 0.01`，下列全量验收口径不再适用。
- 并行数是起始值。用 `watch -n 2 nvidia-smi` 和 `iostat -xz 2` 观察实际负载。若盘上有大量排队且增加并发无收益，首次全量时可用 `H5_WORKERS=4 bash scripts/transfer/h20.sh convert`。若显存不足，先用 `ENCODE_BATCH=16 bash scripts/transfer/h20.sh smoke`，通过后正式命令也加相同前缀。只使用指定卡时，先设置 `CUDA_VISIBLE_DEVICES`，再把 `GPUS` 设为可见卡数。

## 4. 验收和中断恢复

`convert` 结束时自动核对全部 ID 及顺序、形状、类型和块数，抽查每个 HDF5 文件首行的像素一致性与 latent 有限性，并通过真实 Dataset 读取三个划分。完整通过后生成 Linux 配置，保留原有本机配置。可随时用 `bash scripts/transfer/h20.sh check` 复查。

| 参考项 | 数量 |
|---|---:|
| storm 行数 | 3,910 |
| random 行数 | 16,483 |
| 合计行数 / 唯一 ID | 20,393 / 20,273 |
| 训练窗口 / 验证窗口 | 51,447 / 13,710 |
| 12 帧测试窗口 | 14,763 |

恢复粒度为阶段和事件类别。每一类写完才发布到正式目录。已有目标目录会停止写入。中断时先检查 `ls -la "$BASE/result/sevir-data-zarr"/{vil,vil_latent}`，只补缺失的部分。每种类别中途失败会从该类别开头重做。若进程被强制结束，可能留下隐藏的临时目录，确认没有任务在写入后再处理。

例如，若像素两类都已完成、latent 只完成了 storm，可运行以下命令。

```bash
bash scripts/transfer/h20.sh latents random
bash scripts/transfer/h20.sh check
```

若仅缺 random 像素和全部 latent，依次执行 `bash scripts/transfer/h20.sh pixels random`、`bash scripts/transfer/h20.sh latents` 和 `bash scripts/transfer/h20.sh check`。不要同时向同一目录提交多个转换任务。

## 5. 可选的训练检查

下面用基础配置只跑一个训练批次和一个验证批次，输出单独存放。`dim=768` 的正式训练请使用[多卡训练指南](met_training.md)。

```bash
export SEVIR_BASE="${SEVIR_BASE:-$PWD/.sevir}"
BASE="$SEVIR_BASE"
source "$BASE/env/met-sevir/bin/activate"
python train.py --config "$BASE/result/configs/met_sevir_h20.yaml" \
    --output-dir "$BASE/result/runs/smoke-$(date +%Y%m%d-%H%M%S)" \
    --batch-size 1 --num-workers 0 --max-steps 1 \
    --limit-train-batches 1 --limit-val-batches 1
```
