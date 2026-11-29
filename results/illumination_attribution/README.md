# TASK-006A 结果索引

十类已见数据只读归因完成，等待独立验收。所有旧权重、缓存和数组保持原样，外部明细位于 `E:/date/task-006a`。各阶段可复现入口见执行报告。[报告](../../reports/TASK-006A-REPORT.md) · [冻结协议](../../instructions/TASK-006A.md)

表中 `visible_lights` 及 `visible_views` 均按官方评价掩膜是否有正像素统计。物理可见性未经逐灯标注。所有超出 95% 分位的比例均为描述性统计。

- [十类归因表](tables/category-attribution.csv) · [两种官方基线差距](tables/baseline-gaps.csv) · [方法原指标](tables/gaps.csv)
- [逐灯响应](tables/lights.csv) · [均值融合衰减](tables/dilution.csv) · [正响应灯数](tables/light-support.csv) · [掩膜复用及原尺寸检查](evidence/visibility-provenance.json)
- [面积及分辨率](tables/resolution.csv) · [正常区域响应](tables/normal-region.csv) · [配对互补性](tables/pairing.csv)
- [严格失败案例](tables/failures.csv) · [按方法内百分位差选择的案例](tables/rank-cases.csv) · [定位图](figures/localization-cases.pdf)
- [正常开发逐条件分布](tables/development.csv) · [逐特征层汇总](tables/development-layers.csv) · [物件隔离证明](evidence/normal-splits.json) · [可行性估算](evidence/feasibility.json)
- [本地资产及外部明细哈希](evidence/asset-audit.json) · [版本化证据哈希](evidence/published-hashes.json) · [测试日志](evidence/unittests.log)
