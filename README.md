# Persistent Swin-MeT 训练进度 · D512-H768 · W3S6

**[Test200 评估报告](test200/README.md)** · [完整指标 JSON](test200/metrics.json)  
第 72 轮 EMA · 804 个窗口 · CSI-M **0.22360** · FSS-M **0.37850** · CRPS **12.64029**

**已暂停　·　第 72 / 300 轮**　　4 卡　　12-24 18:49 北京时间

- 本轮完成 **120 / 120** 步，累计 **8,640 / 36,000** 步，最近 3 轮平均每轮 34 分 26 秒
- 第 72 轮训练损失 **0.280998**，验证损失 **0.297652**
- 最低验证损失 **0.297652**（第 72 轮），早停计数 0 / 32

![前 72 轮训练与验证损失，最低验证损失出现在第 72 轮](loss_curves.png)

[逐轮指标 CSV](metrics.csv)　·　[基础代码](https://github.com/panqyu/chaosbench_precipitation_met/tree/634bed730c4d6de67be712b3deeff81f746fd0d9)　·　[上一组 in6 训练](https://github.com/panqyu/chaosbench_precipitation_met/tree/met-swin-in6-progress#readme)

<sub>SEVIR 从头训练，3 帧预热、6 步真值监督。单卡 BS 上限 7，每次更新累积 15 批，有效批量 408。按 EMA 验证损失选取最佳模型。</sub>
