# Pure Swin-MeT-768 训练进度

**训练中　·　第 17 / 300 轮**　　4 卡　　12-16 15:15 北京时间

- 本轮完成 **100 / 127** 步，累计 **2,132 / 38,100** 步，最近 3 轮平均每轮 13 分 20 秒
- 第 16 轮训练损失 **0.351650**，验证损失 **0.402482**
- 最低验证损失 **0.402482**（第 16 轮），早停计数 0 / 32

![前 16 轮训练与验证损失，最低验证损失出现在第 16 轮](loss_curves.png)

[逐轮指标 CSV](metrics.csv)　·　[基础代码](https://github.com/panqyu/chaosbench_precipitation_met/tree/d0595a7c79ca31513a12c95200e16d143a38dcb7)　·　[原始 MeT 训练](https://github.com/panqyu/chaosbench_precipitation_met/tree/met-progress#readme)

<sub>SEVIR 从头训练，使用 8×8 交替移位窗口和 EMA 单步验证。训练时对首个历史帧空间块做激活重计算。 约每 2 分钟同步，验证完成后更新曲线。刷新此页查看最新记录。</sub>
