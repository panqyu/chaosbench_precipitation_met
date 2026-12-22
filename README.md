# Pure Swin-MeT-384 训练进度

**训练中　·　第 101 / 300 轮**　　4 卡　　12-22 12:05 北京时间

- 本轮完成 **110 / 127** 步，累计 **12,810 / 38,100** 步，最近 3 轮平均每轮 10 分 57 秒
- 第 100 轮训练损失 **0.282636**，验证损失 **0.283007**
- 最低验证损失 **0.283007**（第 100 轮），早停计数 0 / 32

![前 100 轮训练与验证损失，最低验证损失出现在第 100 轮](loss_curves.png)

[逐轮指标 CSV](metrics.csv)　·　[基础代码](https://github.com/panqyu/chaosbench_precipitation_met/tree/d0595a7c79ca31513a12c95200e16d143a38dcb7)　·　[上一组 Swin 训练](https://github.com/panqyu/chaosbench_precipitation_met/tree/met-swin-progress#readme)

<sub>SEVIR 从头训练，输入 6 帧预测下一帧，保留 48×48 网格。每次更新使用 408 个窗口，按 EMA 单步验证损失选取最佳模型。 约每 2 分钟同步一次，逐轮更新曲线。刷新页面查看最新记录。</sub>
