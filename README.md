# Pure Swin-MeT-384 训练进度

**训练中　·　第 81 / 300 轮**　　4 卡　　12-22 08:26 北京时间

- 本轮完成 **100 / 127** 步，累计 **10,260 / 38,100** 步，最近 3 轮平均每轮 10 分 56 秒
- 第 80 轮训练损失 **0.289255**，验证损失 **0.296288**
- 最低验证损失 **0.296109**（第 79 轮），早停计数 1 / 32

![前 80 轮训练与验证损失，最低验证损失出现在第 79 轮](loss_curves.png)

[逐轮指标 CSV](metrics.csv)　·　[基础代码](https://github.com/panqyu/chaosbench_precipitation_met/tree/d0595a7c79ca31513a12c95200e16d143a38dcb7)　·　[上一组 Swin 训练](https://github.com/panqyu/chaosbench_precipitation_met/tree/met-swin-progress#readme)

<sub>SEVIR 从头训练，输入 6 帧预测下一帧，保留 48×48 网格。每次更新使用 408 个窗口，按 EMA 单步验证损失选取最佳模型。 约每 2 分钟同步一次，逐轮更新曲线。刷新页面查看最新记录。</sub>
