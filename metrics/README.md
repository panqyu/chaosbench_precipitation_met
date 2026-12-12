# MeT · SEVIR 训练进度

[下载交互看板](https://github.com/panqyu/chaosbench_precipitation_met/raw/refs/heads/feature/met-training/metrics/index.html) · [逐轮指标 CSV](metrics.csv) · [训练配置](../configs/met_sevir_768.yaml) · [多卡训练指南](../docs/met_training.md)

![训练损失、验证损失、卡数切换和每轮耗时](loss_curves.png)

这是截至图中轮次的快照。前 6 轮使用 2 卡，第 7 轮起切换到 4 卡，每次完整更新的全局批量保持 408。下载 [index.html](index.html) 后用浏览器打开，可悬停查看数值、单独显示一条曲线或下载逐轮数据。若 GitHub 显示的是源码，选择 **Download raw file**。

## 如何读图

- **训练损失** `train_loss_epoch` 统计本轮所有训练窗口的单步速度预测均方误差。
- **验证损失** `val_loss_epoch` 使用 EMA 权重和完整验证集计算。数值越低越好。连续 32 轮未创新低才触发早停。
- **耗时** 从每轮训练开始算到验证和当轮保存结束。右侧条形图按卡数分组求均值。剩余时间按当前卡数最近至多 3 个连续完整轮次估算，假设后续保持相同速度且训练跑满 300 轮。
- 断点恢复后按实际续训轮次拼接。未完成的轮次、预检和测速不计入图表。累计更新次数从 1 开始计数。

## 更新快照

在仓库根目录使用 Python 3.10 及以上版本。将 `RUN_DIR` 指向正式训练输出目录，`BROWSER` 指向装有中文字体的环境中的 Chrome 或 Chromium 可执行文件。

```bash
python scripts/h20/export_metrics.py --run "$RUN_DIR" --browser "$BROWSER"
```

也可以先在训练环境执行第一条命令，只转移生成的数值表，在绘图环境执行第二条命令。

```bash
python scripts/h20/export_metrics.py --run "$RUN_DIR" --stdout > snapshot.csv
python scripts/h20/export_metrics.py --csv snapshot.csv --browser "$BROWSER"
```

脚本只更新本地 `index.html`、`metrics.csv` 和 `loss_curves.png`，不会自动提交或推送。HTML 内置图表和指标，无需联网。
