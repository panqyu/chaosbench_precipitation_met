# Swin-MeT IN6 持续记忆与逐时刻速度监督

## 训练与推理

仅在 `model_args.persistent_memory: true` 时启用本实验。保留 IN6 的起报时刻、8×8 移位窗口、18 层空间块和第 6、12 层的 GRU。用两个可学习向量区分历史帧和带噪查询，替换滑窗中的绝对帧位嵌入。参数量 133,965,072，从头训练，旧权重不能直接续训。

- 训练时每个样本取 6 帧历史和 12 帧未来。将 18 帧真值平移一帧，形成 17 对输入和目标。第 t 个查询只读取截至 t 的干净帧记忆，分别抽取噪声和流时间，等权计算下一帧 `target - noise` 的速度 MSE。梯度沿真实帧序列回传。每个样本独立初始化记忆。
- 推理时只编码一次 6 帧历史。每生成一帧，10 步 Euler 共用相同记忆，只有积分完成的 latent 才能更新记忆。预报 12 帧执行 120 次速度求值、11 次追加更新。每个集合成员独立递推。
- 验证时保留 EMA 单步 `val_loss`，按 12 个时效的 `val_rollout_mse` 均值选最优权重。逐时效真值只参与对应的速度评分，下一步历史来自独立生成。训练使用真实前缀，推理使用预测前缀，仍有分布差异。

## H100 双卡

训练和评估共用 [实验配置](../configs/met_sevir_768_swin_in6_persistent_h100_2gpu.yaml)。将本次代码和配置同步到两个 Job 的 `workingDir` 后，在有集群权限的终端、仓库根目录分别执行。训练脚本沿用 `scripts/h20/run768.sh`，会预检数据、模型与断点。首次启动从零训练，后续从本实验目录内的兼容断点恢复。

```bash
kubectl create -f configs/k8s_met_sevir_768_swin_in6_persistent_h100_2gpu.yaml
kubectl -n qihou-namespace logs -f job/met-sevir-768-swin-in6-persistent-h100-2gpu

# 训练完成并保存 best.ckpt 后再提交
kubectl create -f configs/k8s_eval_met_sevir_768_swin_in6_persistent_h100_2gpu.yaml
kubectl -n qihou-namespace logs -f job/eval-met-sevir-768-swin-in6-persistent-h100-2gpu
```

每卡微批 4，双卡累积 51 次，有效批量 408。每轮 46,411 个训练窗口，114 次更新，尾批 307 个窗口。BF16，AdamW 学习率 1e-4，EMA 0.999，上限 300 轮，早停耐心 32 轮。单步验证 13,710 个窗口，滚动验证 12,620 个窗口。首轮检查实际显存占用和训练耗时。

评估默认读取 `runs/met_sevir_768_swin_in6_persistent_h100_2gpu/checkpoints/best.ckpt`。Test200 取测试集前 200 个有效事件，预报 5–60 分钟，4 个集合成员。双卡每卡 2 个成员，种子分别为 42、43 和 44、45，按原顺序合并预测后由 rank 0 统计 CSI、FSS、CRPS 等指标。输出到 `outputs/met_sevir_768_swin_in6_persistent_h100_2gpu/test200_best/metrics.json`。单卡复核时可直接执行下列命令。

```bash
python eval.py --config configs/met_sevir_768_swin_in6_persistent_h100_2gpu.yaml --checkpoint runs/met_sevir_768_swin_in6_persistent_h100_2gpu/checkpoints/best.ckpt
```

## 本机小规模验证（2026-12-22）

在 RTX 5060 上从头训练两组 96 维、6 层、记忆宽度 64 的模型。两组使用相同的 256 个 SEVIR 训练窗口和打乱顺序，批量 4，训练 3 轮，各 192 次更新，学习率 5e-4，EMA 0.95，均使用最后一轮 EMA。基线每个窗口只监督第 7 帧，新方案监督 17 个相邻转移，计算量和监督量不同。

| 模型与推理方式 | 速度 MSE ↓ | CSI-M ↑ | 16 池化 CSI-M ↑ | FSS ↑ | CRPS ↓ | 像素 MSE ↓ |
|---|---:|---:|---:|---:|---:|---:|
| 单目标训练，6 帧滑窗 | 0.8722 | 0.1862 | 0.2428 | 0.2712 | 12.9305 | 1051.58 |
| 逐时刻训练，持续记忆 | 0.8263 | 0.1979 | 0.2483 | 0.2848 | 12.2429 | 964.15 |
| 同一份逐时刻权重，每步重算最近 6 帧 | 0.8237 | 0.1997 | 0.2506 | 0.2876 | 12.2045 | 959.23 |

速度 MSE 在同一组 128 个验证窗口上用相同噪声计算 12 个时效的平均值。像素指标另取 16 个验证事件，storm 和 random 各 8 个，每事件随机抽一个窗口，使用冻结的 FlowCast AE 和相同的 4 个成员种子，每帧积分 10 步。CRPS 与像素 MSE 使用 0–255 标度。未使用测试集。

短训中两种逐时刻方案均优于单目标基线，同权重重算滑窗略优。样本量小、只有一个训练种子，且帧嵌入与监督量同时改变，尚不能断言持续记忆本身有增益。正式实验需保留同权重重算对照并检查各时效表现。
