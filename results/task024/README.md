# TASK-024 · 证据索引

**入口：** [完整英文 PDF](../../paper/task024/main.pdf) · [作者审阅与构建说明](../../paper/task024/README.md) · [中文执行报告](../../reports/TASK-024-PAPER.md) · [原始指令](../../instructions/TASK-024.md)。

| 工作 | 本次状态 | 可复核材料 |
|---|---|---|
| A 近三年文献 | DONE，25 个出处，19 篇 2024–2026；早期原始工作另列 | [检索式与日期](literature/search_log.tsv)、[引文元数据](literature/sources.tsv)、[引文—论断](literature/claim_source_map.tsv)、[最近邻差异](literature/nearest_work.tsv)、[审计说明](literature/README.md) |
| B 实际效率 | DONE，1,475 条封存记录；不是复跑 | [覆盖与命令](efficiency/README.md)、[逐项历史差异](efficiency/original-vs-recomputed.csv)、[完整统计](efficiency/audit.json)、[精确来源](efficiency/source-manifest.csv) |
| C 主流对照 | DONE_WITH_GAPS：同交集均值、类别覆盖已核；两项真实作者复评分数 NA | [矩阵](baselines/coverage-matrix.csv)、[交集](baselines/common-support.csv)、[公平性](baselines/fairness.csv)、[缺口](baselines/baseline-gaps.md)、[拟补测成本和条件](baselines/future-cost.csv)、[来源](baselines/source-manifest.json) |
| D 图、表、消融、失败 | DONE；基于去标识汇总和明确示意，不含原始图或热图 | [图证与再现](D/README.md)、[输入 SHA](D/source-manifest.csv)、[图表源数据](D/data/)、[矢量件及表](../../paper/task024/) |
| E 英文稿 | DONE；待作者与独立负责人验收 | [主文件](../../paper/task024/main.tex)、[正文论断/数字到表列](claim-ledger.tsv)、[稿件来源 SHA](manuscript-sources.csv)、[集成检查](paper-qa.json)、[全包 SHA-256](SHA256SUMS.txt) |

源 commit 按原始分支固定，所有提取限于已获准的公开小表、代码、记录与文献；未读原始身份、权重、完整预测、原始图像或未授权实验。SHA-256 对文件原始字节计算，Git blob 是另一种标识，不混用。附属清单覆盖各自组件；顶层清单列出本次所有提交的新/改文件，不自列。数据、代码和发表历史各有不同的可验证边界：公开聚合表不能独立重做像素级评分；几种共享相同标注/队列的结果不算独立样本。工程完成和课题验收/投稿是不同状态。

[独立稿件复核](independent-review.md)：核验最终 PDF、页边界、计时原表、主表数字与类别交集。作图长表的 canonical C20/B40 是跨库统一键；在 Eyecandies 行分别指实际 C12/B24（display_method 为实际方法），不得把六灯方案误报成 20/40 次编码。

## R1 revision

[Efficiency emphasis and qualitative evidence gap](revision-q3/README.md). The earlier independent-review and paper-qa files are receipts for the immutable original PDF (parent commit); they are not checks of the new PDF. See revision-q3 for the additional figure provenance and final revision-specific QA. No original experiment has been rerun.
