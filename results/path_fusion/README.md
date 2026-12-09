# TASK-007A2 结果和复算索引

表征路径与十灯 mean、top2、max 完全交叉。前一轮视角用于逐物件回归和探索性复核，新视角复用同一批隔离正常物件。[执行报告](../../reports/TASK-007A2-REPORT.md) · [协议](../../instructions/TASK-007A2.md) · [冻结配置](frozen.json) · [场景和物件](cases.json)

- 007A 旧视角探索性复核 [完整证据目录](replay) · [mean](replay/matrix-mean.csv) · [top2](replay/matrix-top2.csv) · [max](replay/matrix-max.csv) · [配对效应](replay/paired.csv)
- 060/240 新视角开发实验 [完整证据目录](new) · [mean](new/matrix-mean.csv) · [top2](new/matrix-top2.csv) · [max](new/matrix-max.csv) · [配对效应](new/paired.csv) · [RGB 能量、前景代理与逐灯响应](new/diagnostics.csv)
- 每个目录的 `objects-{类别}-{灯聚合}.csv` 为开发物件上的场景记录，`calibration-{灯聚合}.csv` 为六件独立阈值校准物件，`thresholds-{灯聚合}-{patch 聚合}_{视角聚合}.csv` 为对应的上阈率、配对排名及合成 ROC。空字段表示场景或指标不适用。
- [路径与灯聚合图](effects.pdf) · [实际调用与设备时延](costs.csv) · [逐元素工程回归](smoke.json) · [运行、旧结果回归和研发门槛](receipt.json)
- [测试日志](tests.log) · [源码指纹](source-hashes.json) · [发布文件哈希](published-hashes.json) · [仓库外日志、逐视角评分及输入哈希索引](external-hashes.json)

首轮 Motor 回归超出 AP 容差且程序退出。原文件独立保留。[Motor 回执](first-attempt-motor.json) · [退出状态](first-attempt-exit.txt)

大文件保留在 `E:/date/task-007a2`。正式 M²AD 异常集合不参与本轮实验。
