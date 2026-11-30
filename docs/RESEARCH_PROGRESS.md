# 研究进度

| 工作 | 状态 | 证据或交付物 |
| --- | --- | --- |
| 项目文档初始化 | 已完成文档准备 | [初始化执行记录](../reports/README.md#初始化执行记录) |
| TASK-001 数据集与实验协议审计（2026-11-19） | 已完成，项目负责人验收通过（ACCEPTED） | [审计报告](../reports/TASK-001-REPORT.md) · [验收记录](ACCEPTANCE_LOG.md) · [PR #1](https://github.com/xinnan369/anomaly/pull/1) |
| TASK-002 第一阶段（2026-11-19） | 独立验收通过（APPROVED） | [执行报告](../reports/TASK-002-REPORT.md) · [验收记录](ACCEPTANCE_LOG.md) |
| TASK-002 最终研究闭环（2026-11-23） | ACCEPTED_WITH_EXCEPTION / 有限例外验收通过。七组原版、一组原版故障、独立变体与历史续跑。 | [报告](../reports/TASK-002-REPORT.md) · [合并](https://github.com/xinnan369/anomaly/commit/d1ddbb9d698114ccb616ad96c23565f7f2b1e275) |
| TASK-003 VICAD-Syn 第一版 | ACCEPTED。四类原型及 Car 核心消融可核查，性能结论为真实负结果。 | [报告](../reports/TASK-003-REPORT.md) · [实验结果](../results/vicad_syn/README.md) |
| TASK-004 方法改进与严格验证 | ACCEPTED_WITH_DOCUMENTED_HISTORICAL_EXCEPTION。历史审计保留，已有成果继续使用。 | [执行报告](../reports/TASK-004-REPORT.md) · [预登记](../instructions/TASK-004.md) |
| TASK-005 完整基线和正式消融 | 十二组新增官方基线、100 条 seed 42 消融及 80 条新配对区间已完成。12/12 字节及身份核验通过。独占时延有本机占用证据，待最终独立验收。 | [执行报告](../reports/TASK-005-REPORT.md) · [结果索引](../results/comprehensive_evaluation/README.md) |
| TASK-006A 光照条件正常性归因 | 十类已见数据与四类正常物件隔离诊断完成，实际光照可见性受共享掩膜限制，等待独立验收。 | [执行报告](../reports/TASK-006A-REPORT.md) · [结果索引](../results/illumination_attribution/README.md) |
| TASK-006B 正常残差条件校准 | 正常开发阶段完成，Doll 未通过预登记门槛，独立异常评价暂停。 | [报告](../reports/TASK-006B-REPORT.md) |

更新本页时记录变更日期、任务 ID、状态与可核查的报告链接。重要算法变更另记入[研究决策](RESEARCH_DECISIONS.md)。
