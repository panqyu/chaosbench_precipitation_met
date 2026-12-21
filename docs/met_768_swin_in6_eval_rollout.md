# Pure Swin-MeT 6 帧单卡评估与双卡 rollout 微调

在服务器的 `/workspace/share/code/precipitation/chaosbench_precipitation_met` 仓库根目录运行。将本次的 `configs/`、`met_lfm/model.py`、`scripts/h20/train768.py` 和 `scripts/h20/bench_swin_in6.py` 按相对路径同步到该目录。保留现有 `runs/` 和 `checkpoints/`。在品高 `qihou-namespace` 导入所需的 `k8s_*.yaml`。

## 单卡评估

- 配置为 `configs/eval_met_sevir_768_swin_in6_h100_1gpu.yaml`，Job 为 `configs/k8s_eval_met_sevir_768_swin_in6_h100_1gpu.yaml`。
- 读取 `runs/met_sevir_768_swin_in6_h100_2gpu/checkpoints/best.ckpt` 的 EMA（第 251 轮，31,877 步）。按时间取 SEVIR test 前 200 个有效事件的全部 804 个 VIL 窗口。每个窗口输入最近 6 帧、回填预测 12 帧，每帧 10 次 Euler 更新，集合 4 个成员，种子 42，批量 32，使用 4 个数据加载进程。偏移 7 帧以对齐 13 帧基线。
- 结果写入 `outputs/met_sevir_768_swin_in6_h100_2gpu/test200_best_e251/metrics.json`。比较其他权重时使用单独的输出目录，保持相同的窗口、种子、成员数、步数和批量。

## 双卡测速

如需复测，单独提交 `configs/k8s_bench_met_sevir_768_swin_in6_rollout_h100_2gpu.yaml`。同一 Pod 顺序运行两组，分别从同一份 EMA 初始化，预热 5 次更新，再计时 20 次更新。每次更新固定 K，使两组使用相同的窗口与滚动长度。计时包括供数、前后向、梯度同步、AdamW 和 EMA，排除验证与写盘。测速不保存模型，也不启动正式微调。

双卡 H100 测速记录 `bench.3Uh2HeKi` 中，BS 26 和 BS 34 分别达到 61.44 和 63.78 个窗口/秒。正式微调使用 BS 34，每卡累积 6 次梯度，完整更新的全局批量为 408。测速 Job 保留两组对照。

## 微调与选点

正式微调直接提交 `configs/k8s_met_sevir_768_swin_in6_rollout_h100_2gpu.yaml`。首次从单步模型的最佳 EMA 初始化在线网络和 EMA，重新创建优化器，学习率 5e-5，训练 50 轮。训练随机采样 K，前 K−1 帧无梯度生成，只对第 K 帧计算 V-pred MSE。每轮 46,411 个训练窗口，114 次更新，尾批 307 个窗口。中断后同配置重启会恢复微调目录的最新有效断点。

每轮用 EMA 和固定验证随机种子执行两组全量 latent 验证。两个验证加载器都保留原训练的 25/26 窗口分片，独立于训练 BS。

| 字段 | 计算方式 |
|---|---|
| `val_loss` | 13,710 个单步窗口的速度 MSE，直接和原单步模型的 0.26207355 比较 |
| `val_vpred_step_01` 至 `val_vpred_step_12` | 12,620 个完整窗口的逐时效速度 MSE，分别对应 5–60 分钟 |
| `val_rollout_mse` | 上述 12 个值的等权平均，取最小值保存微调 `best.ckpt` |

第 k 步只用截至该步的历史和独立噪声做 Euler 生成。真值用于构造当步流匹配样本和速度目标，不回填到历史。第 12 步只打分。第 1 步的窗口集合和完整单步验证不同，比较原模型时使用 `val_loss`。CSI、CRPS、FSS 等像素指标由 `eval.py` 单独计算。

日志在 `runs/met_sevir_768_swin_in6_rollout_h100_2gpu/` 的 `events.jsonl`、`logs/*/metrics.csv` 和 `console.log`。每轮事件的 `best_val` 指历史最低 `val_rollout_mse`。正式微调完成后如需评估新权重，可在已分配的单卡环境执行

```bash
python eval.py --config configs/met_sevir_768_swin_in6_rollout_h100_2gpu.yaml \
  --checkpoint runs/met_sevir_768_swin_in6_rollout_h100_2gpu/checkpoints/best.ckpt \
  --device cuda:0 --split test --output-dir outputs/met_sevir_768_swin_in6_rollout_h100_2gpu/test_full_best
```

## 从第 50 轮续训至第 100 轮

1. 等原微调完成，确认原目录的 `events.jsonl` 中第 50 轮记录为 `global_step=5700`、`reason=max_epochs`，并且 `runs/met_sevir_768_swin_in6_rollout_h100_2gpu/checkpoints/epoch_050.ckpt` 已保存。
2. 将更新的 `scripts/h20/train768.py` 和新增的 `configs/met_sevir_768_swin_in6_rollout_resume100_h100_2gpu.yaml` 按原路径上传。保留服务器原有的 `runs/`。在品高导入 `configs/k8s_met_sevir_768_swin_in6_rollout_resume100_h100_2gpu.yaml`，使用两张 H100。
3. 新目录为 `runs/met_sevir_768_swin_in6_rollout_resume100_h100_2gpu/`。首次启动在 `console.log` 检查来源为 `epoch_050.ckpt`，`start` 事件应显示 `next_epoch=51`、`global_step=5700`、`accumulation=6`。第 51 轮结束应为 5814 步，第 100 轮结束应为 11400 步。若中断，重新提交同一 Job 配置会优先恢复新目录中最近保存的完整断点。

续训保留在线模型、EMA、AdamW、历史最优值与等待计数。学习率仍为 5e-5，每卡 BS 34。早停耐心值延长至 100 轮，每 5 轮另存一次，首个为 `epoch_055.ckpt`。新目录只有在全量 `val_rollout_mse` 刷新历史最低值时才写入 `best.ckpt`。若未刷新，评估时沿用原目录的 `best.ckpt`。
