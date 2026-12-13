# TASK-010A · 正常归档结果索引

**STOP_NORMAL_RISK** · [协议](../../instructions/TASK-010A.md) · [完整报告](../../reports/TASK-010A-LOCAL-RESPONSE-REPORT.md)

| 阶段 | 证据 |
|---|---|
| 冻结 | [配置及输入 Git 对象](frozen.json) · [评分入口](../../tools/attribution/local_response.py) · [条件统计入口，未执行真实评价](../../tools/attribution/local_statistics.py) · [虚拟测试](../../tests/attribution/test_local_response.py) |
| 拟合 | [资产](fit-audit.csv) · [系数](coefficients.csv) · [结构判断](structure.json) · [分布](fit-distribution.csv) · [误差](fit-mse.csv) · [封印](fit-seal.json) |
| 校准 | [首次失败及接口修复](calibration-repair.json) · [资产](calibration-audit.csv) · [阈值及来源](thresholds.json) · [逐件](calibration-objects.csv) · [分布](calibration-distribution.csv) · [误差](calibration-mse.csv) · [封印](calibration-seal.json) |
| 开发 | [资产](development-audit.csv) · [逐件](development-objects.csv) · [分布](development-distribution.csv) · [误差](development-mse.csv) · [封印](development-seal.json) |
| 判定 | [正常风险及配对区间](normal-risk.csv) · [门槛](gate.json) |

risk 表的 rate 为方法超阈比例，point、low、high 为该方法减 L0 的点值和 95% 区间，乘 100 得百分点。逐件新增与解除相对 L0。分布中的 score 字段为原生分数，其余为扣除比例。zero 包含所有未改变的值，cap 只统计正值触及半幅下限。L5 无扣除统计。edge 表示 16×16 外圈 60 个 patch，inside 为其余 196 个。

系数表 0–9 为名义光照，fused 为融合图。zero_share 和 upper_share 是类别内十灯比例。仓外 E:/date/task-010a/fit 各类 NPZ 含 u、m、beta、den、raw（未裁剪系数），最后通道对应融合图。development 目录含十类抽样权重。各封印 external 为对应阶段文件原始 SHA-256，tracked 为 LF 规范化文本哈希。首次失败回执保留在 calibration/failure.json，校准重试使用 calibration-2。没有真实测试结果文件。
