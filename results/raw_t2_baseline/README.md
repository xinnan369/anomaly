# TASK-009B2 · 正常归档风险基线

**BASELINE_READY** · [协议](../../instructions/TASK-009B2.md) · [报告](../../reports/TASK-009B2-RAW-BASELINE-REPORT.md)

| 内容 | 证据 |
|---|---|
| 精确父版本、输入 SHA-256 与 30 包绑定 | [配置](frozen.json) · [资产](assets.json) |
| 只读拟合回归 | [逐类核验](fit-checks.csv) · [封印](fit-seal.json) |
| 校准 | [核验](calibration-checks.csv) · [逐件](calibration-objects.csv) · [逐视角](calibration-views.csv) · [Cube](cube.json) · [阈值和来源](thresholds.json) · [封印](calibration-seal.json) |
| 开发 | [核验及权重 SHA](development-checks.csv) · [逐件](development-objects.csv) · [逐视角](development-views.csv) · [封印](development-seal.json) |
| 风险 | [超阈原始计数](counts.csv) · [类内和宏区间](risk.csv) · [判定与配对数组 SHA](decision.json) |

R0 为原始距离，R1 为历史原生 z。逐件 score 为视角峰值的均值，p99 为上阶分位数。逐视角 over 是超阈 patch 数。new 和 cleared 表示从 R1 改为 R0 后新增和解除的数量。risk 表 point、lower、upper 为 R0 减 R1 的比例差及描述性 95% 区间，乘 100 得百分点。counts 的 total 按物件计数，risk 的 macro 按类别等权。

文本哈希规范为 LF，仓外字节哈希不做转换。配对结果位于 E:/date/task-009b2/development/draws.npz，每类第一行是点值，随后 10,000 行与 E:/date/task-009b/audit 中原权重逐行对应。未提交权重或大数组。
