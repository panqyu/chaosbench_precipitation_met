# MeT-768 随机滚动微调进度

**已完成　·　第 50 / 50 轮**　　8 卡　　12-15 09:25 北京时间

- 本轮完成 **114 / 114** 步，累计 **5,700** 步，最近三轮平均每轮 12 分 55 秒
- 第 50 轮训练损失 **0.325949**，验证损失 **0.263832**
- 最低验证损失 **0.263315**（第 3 轮），早停计数 47 / 50

![50 轮微调的训练损失和验证损失，最低验证损失出现在第 3 轮](loss_curves.png)

[逐轮指标 CSV](metrics.csv)　·　[训练代码](https://github.com/panqyu/chaosbench_precipitation_met/tree/fb56cca8ab2205086b0032100295a8dad674d46b)　·　[原始 MeT 训练进度](https://github.com/panqyu/chaosbench_precipitation_met/tree/met-progress#readme)

<sub>从原模型第 150 轮的 EMA 权重开始微调。验证损失按 EMA 单步预测计算，未来一小时的预报效果需单独评估。</sub>
