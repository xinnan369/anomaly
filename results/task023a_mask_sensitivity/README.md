# TASK-023A：两种真值、同一批 ViT-S 封存预测

[阅读中文报告](../../reports/TASK-023A-MASK-SENSITIVITY.md) · [Issue #74](https://github.com/xinnan369/anomaly/issues/74) · [原 PR #73](https://github.com/xinnan369/anomaly/pull/73)。研究为事后分析，未重启原 #71 的评分；没有训练、拟合或推理。

| 文件 | 内容与口径 |
| --- | --- |
| [protocol.json](protocol.json)、[score-release-manifest.json](score-release-manifest.json) | 评分前锁定的 10 类、6 法、统计/采样协议、预测及 H/N 掩膜的摘要；实际运行代码另有 SHA-256 |
| [audit/](audit/) · [preflight/](preflight/) | 三类隔离角色可归属的准入、唯一 claim、终态和独立复核；合成回归与先前失败保留 |
| [outcome.json](outcome.json) | 发布的脱敏结果：总体量、掩膜几何、权重摘要与统计汇总；不是逐件数据 |
| [class-method-points.csv](tables/class-method-points.csv) · [macro-methods.csv](tables/macro-methods.csv) | 120 个类别/口径/方法组合的 AP、AUPRO、风险/阈值、tiny 与连通域；12 个十类等权宏结果及定义类别数 |
| [near-fpr.csv](tables/near-fpr.csv) · [near-fpr-macro.csv](tables/near-fpr-macro.csv) | 720 个类别行；72 个宏行。50%、75%、90% 召回目标，7px/14px 环，含实际召回与分母 |
| [contrasts-and-did.csv](tables/contrasts-and-did.csv) | 每口径 5 项对照、另 2 项逐抽差中差；pp、普通 95%、校正 97.5% 及预定工程尺度 |
| [class-deltas-leave-one.csv](tables/class-deltas-leave-one.csv) | 120 个逐类差/逐一留一敏感性行；正值表示该行左方案更优 |
| [mask-overlap.csv](tables/mask-overlap.csv) · [populations.csv](tables/populations.csv) · [area-identity.csv](tables/area-identity.csv) | H/N 交并差与空视角切换；20 类/口径总体量；逐件 P/A 面积一致性只发布类级汇总 |
| [主差区间图](tables/primary-intervals.svg) · [两项差中差图](tables/did-intervals.svg) | 粗线普通 95%；细线双侧校正 97.5%；点及轴单位均为百分点 |
| [historical-vitb-anchor.json](historical-vitb-anchor.json) · [backbone-H-only.csv](tables/backbone-H-only.csv) | ViT-B 仅引用既有 H 档案与 ViT-S/H 并列；不计算跨骨干交互区间 |
| [failures-and-missing.csv](tables/failures-and-missing.csv) | 本次 240 个 AUPRO 端点均定义。跨骨干交互不可配对、ViT-B/N 不在授权范围，均不补造 |
| [delivery-manifest.json](delivery-manifest.json) | 公开结果、回执和预冻结程序的 SHA-256 索引；不列实际文件私有路径 |

CSV 的 AP、AUPRO、召回和 FPR 是比例（0–1），差值列名带 `_pp` 的为百分点；中文报告的方法表改为百分数。点估计不用 bootstrap 替代。未发布原始身份、逐件标签/掩膜/预测、完整 bootstrap 权重或完整向量。原 TASK-023 阻塞与此次补充结论分开，不合并 PR、不自动进入下一任务。
