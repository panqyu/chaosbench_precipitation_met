# MeT-768 Fourier AP 微调进度

**训练中　·　第 22 / 50 轮**　　4 卡　　12-15 16:40 北京时间

- 本轮完成 **100 / 127** 步，累计 **2,767 / 6,350** 步，最近 3 轮平均每轮 13 分 17 秒
- 第 21 轮训练损失 **0.331404**，验证损失 **0.263268**
- 最低验证损失 **0.263268**（第 21 轮），早停计数 0 / 50

![前 21 轮训练与验证损失，最低验证损失出现在第 21 轮](loss_curves.png)

[逐轮指标 CSV](metrics.csv)　·　[基础代码](https://github.com/panqyu/chaosbench_precipitation_met/tree/fb56cca8ab2205086b0032100295a8dad674d46b)　·　[原始 MeT 训练](https://github.com/panqyu/chaosbench_precipitation_met/tree/met-progress#readme)　·　[随机滚动微调](https://github.com/panqyu/chaosbench_precipitation_met/tree/met-rollout-progress#readme)

<sub>从原模型第 150 轮的 EMA 权重开始微调。验证损失按 EMA 单步预测计算，一小时预报效果需另行评估。 约每 2 分钟同步，验证完成后更新曲线。刷新此页查看最新记录。</sub>
