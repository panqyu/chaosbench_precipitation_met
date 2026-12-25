# Swin-MeT 训练进度 · W3S12 · PS2 · GRU FP32

本次从零开始训练，仅 GRU 递推使用 FP32，其余模块沿用 BF16 混合精度。下方保留原版 14 轮记录。

**训练中　·　第 1 / 300 轮**　　4 卡　　12-25 14:23 北京时间

- 本轮完成 **120 / 145** 步，累计 **120 / 43,500** 步
- 首轮验证完成后显示损失和验证改进率。

![第 1 轮已完成 120 步](loss_curves.png)

[新训练逐轮指标 CSV](metrics.csv)　·　[上一组 W3S6](https://github.com/panqyu/chaosbench_precipitation_met/tree/met-swin-w3s6-progress#readme)

## 原版与新训练

原版已停在第 14 轮（2,030 步），最低 EMA 验证损失 **0.082747**，验证改进率 **45.24%**。

[原版看板](original/README.md)　·　[原版逐轮指标](original/metrics.csv)

<details>
<summary>展开原版 14 轮曲线</summary>

![原版训练与验证曲线](original/loss_curves.png)

</details>

3 帧预热后进行 12 次单步预测，每步都输入真值。`val_skill` 衡量模型相对直接复制上一帧真值的均方误差降幅，越高越好。

本次探索实验合并原训练集和验证集训练，用原测试集验证并选择最佳 EMA 权重。以上指标不能作为独立测试成绩。

<sub>SEVIR · D512-H768 · PS2 · 单卡 BS 上限 16 · 梯度累积 7 次 · 有效批量 408。 约每 2 分钟同步进度，每轮验证后更新曲线。</sub>
