# Persistent Swin-MeT W3S6 的 SEVIR 基线

[进度分支](https://github.com/panqyu/chaosbench_precipitation_met/tree/met-swin-w3s6-progress)记录 D512-H768、4 个 GRU 的训练曲线，指向[基础提交 634bed7](https://github.com/panqyu/chaosbench_precipitation_met/tree/634bed730c4d6de67be712b3deeff81f746fd0d9)。评估以[该模型的配置](../configs/met_sevir_512_h768_gru4_ps1_persistent_w3s6_h100_2gpu.yaml)为准。模型使用 6 帧历史，预测未来 5–60 分钟的 12 帧 VIL。

| 对照 | 参数量 | 要回答的问题 | 这次如何实现 |
|---|---:|---|---|
| [ConvLSTM（2015）](../configs/baseline_convlstm_2015_in6.yaml) | 0.896 M | 原始时序记忆基线 | [原文式 3、图 3、§4.2](https://arxiv.org/pdf/1506.04214) 的 2×2 分块、双层 64 通道、3×3 卷积、窥孔连接和独立预报网络，拼接两层隐状态读出 |
| [SimVP v1](https://arxiv.org/abs/2206.05099) | 14.91 M | 全卷积时空预测能否匹配复杂骨干？ | [原始 Inception 版](https://github.com/gaozhangyang/SimVP-Simpler-yet-Better-Video-Prediction)，空间宽度 64、时间宽度 256，空间深度 4、时间深度 8，6→6 连续两次，共享权重，12 帧联合反传 |
| [Earthformer](https://proceedings.neurips.cc/paper_files/paper/2022/hash/a2affd71d15e8fedffe18d0219f4837a-Abstract.html) | 8.66 M | 直接预测整个时空块的 Transformer 与逐帧模型有何差异？ | [官方 SEVIR 384 配置](https://github.com/amazon-science/earth-forecasting-transformer/blob/7732b03bdb366110563516c3502315deab4c2026/scripts/cuboid_transformer/sevir/earthformer_sevir_v1.yaml)，历史长度改为 6，直接输出 12 帧 |

- 公开 [Earthformer SEVIR 配置](https://github.com/amazon-science/earth-forecasting-transformer/blob/7732b03bdb366110563516c3502315deab4c2026/scripts/cuboid_transformer/sevir/earthformer_sevir_v1.yaml) 采用两级宽度和深度 [1, 1]。本地构造器使用 6 帧和 13 帧历史时分别有 8,658,501 和 8,659,677 个参数。改短历史只能解释 1,176 个参数的变化。论文表中的 15.1 M 与该实现的差异尚未定位，主表采用实测值。

## 数据与评分

- 384×384 原始 VIL。训练截止 2019-01-01 前，验证集截至 2019-06-01 前，之后是测试集。storm 步长 4，random 步长 12。独立窗口从下标 7 开始，首个输入为下标 7–12，首个预报目标为 13–24。测试时均不读取未来真值作为条件。
- W3S6 训练取下标 9–18，先预热 3 帧，再以真实前缀监督 6 次相邻转移，首个目标仍为下标 13。训练与验证分别为 48,929 和 13,165 个窗口。基线联合监督 12 个时效，需要更长的完整窗口，分别为 46,411 和 12,620 个。不要把不同任务的验证损失横向排名。
- 本机按默认像素缺测筛选会得到 45,874 和 10,910 个训练和验证窗口。为跟随在训模型，像素基线训练和选点用 `vil_latent` 中的事件 ID 映射到 `vil` 索引。像素模型仍只读原始 VIL 作为网络输入，255 置零后除以 255。集群需提供同一份 latent 索引和统计文件。启动时对照窗口数，若不一致先核实数据版本。
- 统一走 `eval.py` 的像素筛选，缺测比例不超过 1%。Test200 取按时间排序的前 200 个有效事件的全部 804 个窗口。最终报告建议另跑完整测试集，本机为 14,763 个窗口。将所有评估 YAML 的 `eval_args.limit_events` 设为 `null`，输出另存到独立目录。调参、选点均限验证集。
- 以原始 0–255 标度的 CSI-M、16×16 最大池化 CSI-M、CSI-181/219、FSS 和 MSE 为主，同时看 5、30、60 分钟。沿用 [StreamingMetrics](../met_lfm/metrics.py) 的六个阈值 16、74、133、160、181、219，CSI 取严格大于，FSS 取大于等于。先按时效累计命中、漏报、虚警，再对有效时效和阈值平均。
- 确定性模型只有一个结果，代码中的单成员 CRPS 等于 MAE，表格留空。生成模型按 4 个成员的均值算确定性指标，按像素拟合高斯分布算 CRPS。每个预报块用 10 步 Euler，批量 8，成员种子 42–45。若比较单次预报，生成模型可额外单独评估 1 个成员，另存一张表。

## 在 MET 仓库根目录运行

已安装 MET 环境时确认有 `einops`。先在可联网的机器上执行一次准备脚本，按固定提交拉取网络定义及上游提供的许可文件。SimVP 的同目录导入调整为包内相对导入。离线训练节点需一并复制 `met_lfm/_upstream/`，该目录不进入 Git。ConvLSTM 可直接运行。

```bash
python scripts/prepare_baselines.py
```

配置默认使用 `/workspace/data/sevir/sevir-data-zarr`。其他环境复制同目录下的 `*.local.yaml` 副本，修改 `data_args.zarr_root`。下面各行是独立的单卡任务。

```bash
python train.py --config configs/baseline_convlstm_2015_in6.yaml
python train.py --config configs/baseline_simvp_in6.yaml
python train.py --config configs/baseline_earthformer_in6.yaml
```

### 三个确定性模型的 H100 训练

将训练代码、配置及上游模型一并同步至 `/workspace/share/code/precipitation/chaosbench_precipitation_met`。以下每个 Job 用一张 H100 80 GB。沿用原有三个 Job 的文件路径，实验名和输出目录已区分，旧断点不可用于续训。

```bash
kubectl create -f configs/k8s_baseline_convlstm_ed_in6_h100_1gpu.yaml
kubectl create -f configs/k8s_baseline_simvp_in6_h100_1gpu.yaml
kubectl create -f configs/k8s_baseline_earthformer_in6_h100_1gpu.yaml
```

| 模型 | 每卡批量 × 累积 | 训练损失与优化器 | 最大轮数 / 早停耐心 | 验证选点 |
|---|---:|---|---|---|
| ConvLSTM（2015） | 32 × 1 | BCE，RMSprop 0.001，alpha 0.9 | 100 / 20 | 像素 MSE 最低 |
| SimVP v1 | 8 × 2 | MSE，Adam + OneCycleLR，峰值 0.01 | 100 / 无 | 像素 MSE 最低 |
| Earthformer | 16 × 2 | MSE，AdamW 0.001，20% 线性预热后余弦衰减 | 100 / 20 | 六阈值平均 CSI 最高 |

- **ConvLSTM**　文件名保留 `convlstm_ed`，实际读取 `baseline_convlstm_2015_in6.yaml`。使用两层编码器的最终隐状态和细胞状态初始化独立的两层预报器，预报器自主递推。按[原文 §4.2](https://arxiv.org/pdf/1506.04214#page=7)采用雷达结构和交叉熵。连续 VIL 除以 255 后直接作为软目标，推理使用 sigmoid。RMSprop 参数取自原文 §4.1，雷达小节未单列优化参数。本文将原始 5→15 适配为 6→12，批量、训练轮数及按 MSE 早停均为本地设置。
- **SimVP**　采用 [main.py](https://github.com/gaozhangyang/SimVP-Simpler-yet-Better-Video-Prediction/blob/4dcd4451282e014573ca4346ced8223e342f7893/main.py) 的网络与批量默认值和 [exp.py](https://github.com/gaozhangyang/SimVP-Simpler-yet-Better-Video-Prediction/blob/4dcd4451282e014573ca4346ced8223e342f7893/exp.py#L66-L74) 的优化器。按[原论文长时预测实验](https://arxiv.org/pdf/2206.05099#page=7)递推并取 100 轮，第二块只接收第一块预测。训练和验证使用所有对应窗口，按每次优化器更新推进一次学习率。
- **Earthformer**　依据上文的官方 SEVIR v1 YAML，权重衰减 0、梯度裁剪 1、有效批量 32。按[上游验证逻辑](https://github.com/amazon-science/earth-forecasting-transformer/blob/7732b03bdb366110563516c3502315deab4c2026/scripts/cuboid_transformer/sevir/train_cuboid_sevir.py#L545-L558)汇总全部验证窗口与时效，按原始 VIL 大于等于各阈值计算命中和并集，取六个 CSI 的均值。此指标只用于选点。最终对比统一使用 MET 的逐时效测试指标。
- **H100**　保留 BF16 混合精度。每轮第二次优化器更新后查看 `TRAIN_MEMORY` 中的 `peak_GiB` 与 `reserved_GiB`。这些批量仅经过本机小批量估算。若显存不足，三者依次可退至 16×2、4×4、8×4，保持各自有效批量。训练种子依次为 42、1、0。三份配置默认评估 Test200。

### 独立评估与合表

每个新训练目录的 `checkpoints/` 应有一份带轮次编号的最优权重，`last.ckpt` 仅供恢复。下面的 Bash 示例会检查最优文件唯一性。W3S6 使用训练服务写出的 `best.ckpt`。若实际目录不同，请替换路径。

```bash
set -eu
for pair in convlstm_2015:convlstm_2015_in6 simvp:simvp_v1_in6 earthformer:earthformer_in6_csi; do
  model=${pair%%:*}
  set -- runs/"${pair#*:}"/checkpoints/[0-9]*.ckpt
  test "$#" -eq 1 && test -f "$1" || exit 1
  python eval.py --config "configs/baseline_${model}_in6.yaml" --checkpoint "$1"
done

run=met_sevir_512_h768_gru4_ps1_persistent_w3s6_h100_2gpu
python eval.py --config "configs/$run.yaml" --checkpoint "runs/$run/checkpoints/best.ckpt"
python scripts/compare_baselines.py outputs/{convlstm_2015_in6,simvp_v1_in6,earthformer_in6_csi}/test200_best/metrics.json \
  "outputs/$run/test200_best/metrics.json"
```

合表脚本读取独立评估的 `metrics.json`，核对数据划分、实际有序事件和起报时刻的摘要、预报时效、阈值和池化方式，另核对集合设置。旧结果若缺少 `window_digest`，用新评估入口重算。任何含验证或测试数据参与训练的暴露组均排除。
