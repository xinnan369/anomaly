# TASK-007A 结果索引

固定窗口、阻尼、正常物件划分和 RGB 场景在执行前登记。开发数据来自既有正常训练集的隔离物件，合成定位与两视角对象指标属于机制试验。[协议](../../instructions/TASK-007A.md) · [冻结配置](frozen.json) · [物件与场景清单](cases.json) · [执行报告](../../reports/TASK-007A-REPORT.md)

- [原始路径逐元素回归](smoke.json) · [独立范数复核](norm-smoke.json) · [工程复核回执](norm-smoke-receipt.json) · [输入、耗时与门槛回执](receipt.json) · [实际 block 调用和时延](costs.csv) · [正常轨迹诊断](trajectory.csv)
- [类别、场景、方法与背景响应](scenes.csv) · [主要配对效应及区间](paired.csv) · [主要效应图](effects.pdf)
- [patch max 与视角 max](threshold-peak_max.csv) · [patch max 与视角 mean](threshold-peak_mean.csv) · [patch top5 与视角 max](threshold-top5_max.csv) · [patch top5 与视角 mean](threshold-top5_mean.csv)
- 逐物件主要场景汇总见 [Car](objects/Car.csv)、[Cube](objects/Cube.csv)、[Doll](objects/Doll.csv)、[Ring](objects/Ring.csv)、[Bird](objects/Bird.csv)、[Motor](objects/Motor.csv)、[Teapot](objects/Teapot.csv)、[Tube](objects/Tube.csv)、[Dice](objects/Dice.csv)、[Holder](objects/Holder.csv)
- [单元测试](tests.log) · [源码和配置 SHA-256](source-hashes.json) · [交付证据 SHA-256](published-hashes.json) · [仓库外日志、逐视角评分与输入哈希清单 SHA-256](external-hashes.json)

原图输入逐文件 SHA-256、全部逐视角分数、资源回执与详细日志保留在 `E:/date/task-007a`。项目记录大文件的哈希和实际位置。
