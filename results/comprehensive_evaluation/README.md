# TASK-005 结果索引

**十二组官方基线与正式 seed 42 消融已完成。** 十二组通过完整性回查，研究交付获 ACCEPTED_WITH_EXCEPTION，独占 GPU 时延未测。PR #6 待正式审批及合并。[有限例外验收](https://github.com/xinnan369/anomaly/pull/6#pullrequestreview-6102320741)。原始数据、检查点、特征缓存及数组保存在仓库外，原实验目录保持只读。

- [执行报告与恢复入口](../../reports/TASK-005-REPORT.md) · [预登记协议](../../instructions/TASK-005.md)
- [本地资产审计](evidence/resource-audit.json) · [既有证据与本轮自检](evidence/verification.md)
- [十二组官方基线状态](tables/official-progress.csv) · [十类可用本机指标](tables/local-results.csv) · [分覆盖范围宏平均](tables/coverage-macro.csv)
- [B0–B9 主矩阵](tables/ablation.csv) · [seed 42 宏平均](tables/macro-seed42.csv) · [80 条组件区间](tables/component-ci.csv) · [组件对照图](figures/component-paired-bootstrap.pdf)
- [作者公开基线，分列参考](../vicad_refinement/metrics/published-baseline-reference.csv) · [TASK-002 本机基线](../baselines/README.md)
- [同覆盖范围的本机基线比较](tables/same-coverage-baseline.csv) · [逐指标提升和下降计数](tables/paired-change-counts.csv)
- [历史 B6/B0 物件级区间](tables/historical-paired-ci.csv) · [配对区间图](figures/historical-paired-bootstrap.pdf) · [三种子稳定性图](figures/historical-seed-stability.pdf)
- [Bird 缓存／端到端时延](evidence/bird-runtime.json) · [Bird 共享负载探针](figures/bird-runtime.pdf) · [独占时延阻塞](evidence/gpu-exclusivity.json) · [实际参数与存储](evidence/parameter-audit.json)
- [模型结构图与原研究材料](../vicad_refinement/README.md)

TASK-004 的历史预留类别成绩仍沿用其确认性定义。新增消融、区间与部署时延均作为补充或探索性证据。B0 为 TASK-004 使用同一检查点的配对 v1。TASK-003 独立训练结果见原目录。[TASK-003](../vicad_syn/README.md)

- [十二组运行成本](tables/official-costs.csv) · [12/12 字节及跨模型身份核验](evidence/official-verification.json) · [冻结掩膜核验](evidence/mask-audit.json)
- [中断与独立复验](evidence/interruption.json) · [保留的扩展产物索引](evidence/deferred-repeat-index.json) · [正负定位案例](figures/bird-localization-cases.pdf)
