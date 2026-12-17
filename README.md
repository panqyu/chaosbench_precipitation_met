# Pure Swin-MeT-768 正则化续训

**本轮完成　·　第 158 / 300 轮**　　4 卡　　12-18 06:31 北京时间

- 本轮完成 **127 / 127** 步，累计 **20,066 / 38,100** 步，最近 3 轮平均每轮 13 分 32 秒
- 第 158 轮训练损失 **0.267044**，验证损失 **0.268371**
- 最低验证损失 **0.266078**（第 147 轮），早停计数 11 / 32

第 1–85 轮沿用原实验。第 86 轮起从原最佳权重和优化器状态续训，权重衰减调至 0.01，DropPath 从首层的 0 递增至末层的 0.2。

![前 158 轮训练与验证损失，最低验证损失出现在第 147 轮](loss_curves.png)

[逐轮指标 CSV](metrics.csv)　·　[原实验第 1–101 轮快照](https://github.com/panqyu/chaosbench_precipitation_met/tree/5dd2cb8031e346bff6b7d2e612e958f61057022a#readme)　·　[基础代码](https://github.com/panqyu/chaosbench_precipitation_met/tree/d0595a7c79ca31513a12c95200e16d143a38dcb7)　·　[原始 MeT 训练](https://github.com/panqyu/chaosbench_precipitation_met/tree/met-progress#readme)

<sub>SEVIR 使用 8×8 交替移位窗口和 EMA 单步验证。首个历史帧空间块启用激活重计算。 约每 2 分钟同步，验证完成后更新曲线。刷新此页查看最新记录。</sub>
