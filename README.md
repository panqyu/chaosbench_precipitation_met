# Pure Swin-MeT-768 训练进度

**已暂停　·　第 101 / 300 轮**　　4 卡　　12-17 09:57 北京时间

- 本轮完成 **127 / 127** 步，累计 **12,827 / 38,100** 步，最近 3 轮平均每轮 13 分 14 秒
- 第 101 轮训练损失 **0.270059**，验证损失 **0.279332**
- 最低验证损失 **0.274728**（第 85 轮），早停计数 16 / 32

![前 101 轮训练与验证损失，最低验证损失出现在第 85 轮](loss_curves.png)

[逐轮指标 CSV](metrics.csv)　·　[基础代码](https://github.com/panqyu/chaosbench_precipitation_met/tree/d0595a7c79ca31513a12c95200e16d143a38dcb7)　·　[原始 MeT 训练](https://github.com/panqyu/chaosbench_precipitation_met/tree/met-progress#readme)

<sub>SEVIR 从头训练，使用 8×8 交替移位窗口和 EMA 单步验证。训练时对首个历史帧空间块做激活重计算。 约每 2 分钟同步，验证完成后更新曲线。刷新此页查看最新记录。</sub>
