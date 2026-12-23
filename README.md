# Persistent Swin-MeT 训练进度 · D512-H768 · W3S6

**训练中　·　第 42 / 300 轮**　　8 卡　　12-24 05:16 北京时间

- 本轮完成 **110 / 120** 步，累计 **5,030 / 36,000** 步，最近 3 轮平均每轮 17 分 21 秒
- 第 41 轮训练损失 **0.304549**，验证损失 **0.369706**
- 最低验证损失 **0.369706**（第 41 轮），早停计数 0 / 32

![前 41 轮训练与验证损失，最低验证损失出现在第 41 轮](loss_curves.png)

[逐轮指标 CSV](metrics.csv)　·　[基础代码](https://github.com/panqyu/chaosbench_precipitation_met/tree/634bed730c4d6de67be712b3deeff81f746fd0d9)　·　[上一组 in6 训练](https://github.com/panqyu/chaosbench_precipitation_met/tree/met-swin-in6-progress#readme)

<sub>SEVIR 从头训练，3 帧预热、6 步真值监督。单卡 BS 上限 7，每次更新累积 8 批，有效批量 408。按 EMA 验证损失选取最佳模型。 约每 2 分钟同步一次，逐轮更新曲线。刷新页面查看最新记录。</sub>
