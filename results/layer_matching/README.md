# TASK-010C 结果索引

**STOP_NORMAL_RISK · E3 NOT_RUN**。本目录只有正常阶段的匹配结果和测试资产的字节核验记录。[报告](../../reports/TASK-010C-LAYER-MATCHING-REPORT.md) · [协议](../../instructions/TASK-010C.md)

- [冻结配置](frozen.json)绑定 Git 对象。[预检](audit.json)记录 20 份缓存、280 份归档和 SHA-256。原预检位于 E:/date/task-010c/audit1。
- [fit](fit.json)、[校准](calibration.json)和[开发](development.json)按类记录 gamma、尺度、逐灯均值与标准差及原始图统计。[开销](cost.csv)列出逐层计时和灯均值回归误差。各阶段同名前缀的 -norms.csv 记录每视角批次范数范围，fit 复用完整参考批。
- [fit 回归](fit-regression.csv) · [校准回归](calibration-regression.csv) · [开发回归](development-regression.csv)。每类首件首视角对照历史 B8。原来正常归档仍为权威输入。
- [阈值与来源](thresholds.json) · [校准逐件](calibration-objects.csv) · [开发逐件](development-objects.csv) · [校准风险](calibration-risk.csv) · [开发风险](development-risk.csv)。v0–v11 为每视角超阈格数。新增及解除相对 M8。macro 行按类等权汇总比例，计数为合计。
- [配对区间](intervals.csv)为 Mavg 减 M8，单位为比例。乘 100 得百分点。[物件判定变化](changed-objects.csv)完整列出两件的五种方法。[核验回执](verification.json)来自封印后正常数据复核。
- [fit 封印](fit-seal.json) · [校准封印](calibration-seal.json) · [开发封印](development-seal.json)。head 指启动时的提交。仓内输出按 LF 规范化摘要，仓外文件按原字节。仓外根目录 E:/date/task-010c 下 fit1、calibration1、development1 分别对应三个 attempt。每类 NPZ 保存有序身份、五种图和物件分数，另存两新层逐灯距离、B8 抽查和开发整数权重。未上传数组。
