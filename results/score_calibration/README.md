# TASK-009B · 正常校准证据

**BLOCKED_C2_REGRESSION** · [协议](../../instructions/TASK-009B.md) · [报告](../../reports/TASK-009B-SCORE-CALIBRATION-REPORT.md)

- [冻结参数与输入绑定](frozen.json) · [30 个归档的字节及头部回执](assets.json) · [预检封印与抽样 SHA](audit-seal.json)
- [拟合参数](fit.json)（视角顺序为 0° 至 330°，步长 30°。u、t 分别是共同中心与尺度。V、Q、lambdas 的顺序为中心、对数尺度。maps 包含九种方法的中心、尺度、斜率和截距。）
- [逐类收缩与退化](shrinkage.csv) · [历史拟合与逐灯复算](fit-checks.csv) · [拟合封印](fit-seal.json)
- [校准失败和只读算术诊断](blocked.json) · [复核脚本](../../tools/attribution/score_boundary_audit.py)

封印 tracked 为工作树文本统一 LF 后的 SHA-256，external 为 E:/date/task-009b/audit 下 NPY 原始字节 SHA-256。每类 pairs 是视角对的 patch 索引，weights 是物件重抽计数。两者均未用于开发评价。没有有效的校准封印、开发指标、置信区间或科研通过结论。
