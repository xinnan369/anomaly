# TASK-011A 正常风险审计

[正式报告](../../reports/TASK-011A-RISK-IDENTIFIABILITY-REPORT.md) · [授权与预登记](../../instructions/TASK-011A.md) · [实现](../../tools/attribution/risk_audit.py)

**RISK_GATE_AUDITED / THRESHOLD_SENSITIVE**。以下各比例乘 100 为百分数或百分点。pair 一律左减右，新增表示仅左侧超阈，解除表示仅右侧超阈。nonraw_minus_raw 将第一组反号，其余方向不变。

|证据|定义|
|---|---|
|[配置](frozen.json)、[输入回执](assets.json)、[运行回执](receipt.json)|输入 SHA 按 Windows 工作树实际字节，历史文本封印另按 LF 校验。输出 CSV 按 LF 保存。无仓外文件。|
|[抽样摘要](weights.csv)|用历史生成规则在内存重建的 NPY SHA-256，逐项对照原声明。|
|[原生边距](margins.csv)|60 校准和 59 开发物件，ratio 是分数除以该方法该类原物件阈值，margin 是分数减阈值。不同方法的绝对边距不可直接比较。|
|[历史四格](paired.csv)|按类别列出共同超阈、共同未超阈、新增、解除及对宏差贡献。shared_source 为双方共有的物件阈值来源，空白为无。|
|[删除诊断](leave_one.csv)|每次在同一类配对删除一个校准身份。drop 是相对下降量，gap 是原最大值与次大值之差，flip 是相对原始布尔变化数。未保存新阈值。|
|[敏感范围](ranges.csv)|每类六种情况等权，宏范围端点为各类极值的等权平均。|
|[区间](intervals.csv)|原固定校准的点差及区间、摘要最大误差。joint 为校准和开发共同重抽的物件风险敏感性，格风险不做联合重抽。|
|[保守上界](bounds.csv)、[零事件例子](sizes.csv)|每类新增概率上界与等权宏上界。alpha 是上尾预算，target 是容许上界。|
|[前瞻数学设计](design.csv)|n 为每类件数，标签 5_2 表示新增 5%、解除 2%，hot 为第一类 20%/0%、其余 2%/2%。se 为解析标准误，sd 为模拟标准差。probability 是旧规则通过概率，mcse 和 Wilson 区间描述模拟误差。|
