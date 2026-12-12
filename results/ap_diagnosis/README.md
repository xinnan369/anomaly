# TASK-009A · 已见真实缺陷定位差距

[授权](https://github.com/xinnan369/anomaly/issues/29) · [协议](../../instructions/TASK-009A.md) · [执行报告](../../reports/TASK-009A-AP-DIAGNOSIS-REPORT.md)

| 文件 | 阅读方法 |
|---|---|
| [冻结配置](frozen.json) · [外部资产](tables/assets.json) | assets 按类给出输入文件 SHA、权重、排序数组及逐类完成回执的 SHA。外部文件在 E:/date/task-009a 下。 |
| [分数和峰值](tables/metrics.csv) · [复核和尺度](crosscheck.csv) | ap 为类内全像素 AP，within_ap 为非空视角等权，angle_ap 为有阳性的方位各自合池再平均。all 与 noDoll 都按类别等权。direct 是原点、抽样 0、9999 的最大分量误差。 |
| [损失](tables/loss.csv) · [差值](tables/contrasts.csv) | P 为 AP，A–D 是精度损失，nP 至 nD 是像素基数。差值表中 gap 为左方法 AP 减右方法 AP，组项为右方法损失减左方法损失。 |
| [配对区间](tables/intervals.csv) | 10,000 次同权配对重采样，按类别与物件标签分层。描述性 95% 分位区间。 |
| [工作点](tables/operating.csv) | 每类及五个固定方法跨类合池。P 为 TP 数，A–D 为 FP 数，fraction 为实际选中比例。 |
| [区域](tables/regions.csv) · [配对](tables/paired.csv) | limit 为背景 FPR 上限或原冻结阈值。recover 为 T2 检出而 INP 漏检，lost 反向。 |
| [标签差异](tables/disagreements.csv) | 每行一件一视角。保留物件哈希、角度、元数据及融合掩膜标签。 |
| [外部可行性](external-data.csv) · [执行索引](run.json) | 仅核查已登记本地资料。没有授权访问新数据源。 |

数值按比例表示，乘 100 后是百分数或百分点。空栏表示不适用或无有效分母。原始与校准图分列，未为无阈值方法构造正常阈值。仓库不含原图、热图和抽样数组。

[逐视角峰值](peaks/) 按类别保存。每行一个非空视角，记录物件哈希、角度、各方法行优先首个最大值至最近掩膜阳性的距离（px）和是否并列（tie）。
