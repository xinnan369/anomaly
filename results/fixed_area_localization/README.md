# TASK-014 · 逐件固定报警面积

[报告](../../reports/TASK-014-FIXED-AREA-REPORT.md) · [协议与复算](../../instructions/TASK-014.md) · [冻结摘要](freeze.json) · [重排](../../tools/attribution/fixed_area_math.py) · [评价](../../tools/attribution/fixed_area.py) · [测试](../../tests/attribution/test_fixed_area.py)

**GO_FIXED_AREA_EXPLORATORY，等待独立验收。** 已见十类。P 保留 A 逐件分数，采用 B 排序。Q 反向，V 逐视角，U 使用插值替代 S，Bcal 只改变 B 的阈值。

## 复核入口

- [探针](probe-seal.json) → [fit](fit-seal.json) → [校准](calibration-seal.json) → [开发](development-seal.json) → [测试](test-seal.json)。各阶段输入文件见同前缀 inputs，回放差见 replay，时间见 cost。仓内 SHA-256 以 LF 计，仓外按文件原字节。每个阶段的 head 指向运行前提交。
- [校准来源](calibration-source.csv)、[预算](calibration-budget.csv)、[阈值](thresholds.json)、[开发风险](development-effects.csv)、[测试宏结果](test-effects-macro.csv)和[逐类示例](test-effects-Bird.csv)。分数和比例均为小数。low/high 为 95%，lower975/upper975 为 97.5%。仅 P−A、P−B 的 AP 使用校正区间作主检验。未定义项留空。
- [宏表导出](../../tools/attribution/export_fixed_area.py)仅在初次分表漏掉宏行后对空目标执行。[补充摘要](derived.json)记录宏表、原测试封印和导出器。仓库根目录执行 `python -B tools/attribution/verify_fixed_area.py` 运行[无 GPU 核验](../../tools/attribution/verify_fixed_area.py)。完整 10,000 次抽样在 `E:/date/task-014/{development,test}/类别-draws.npz`，键为方法名加下划线和指标，首行为原估计。对比用相同序号相减后跨类平均。原始逐灯图与原生分数保留在 TASK-013 封印路径，未复制进 Git。
- [逐件 AP](test-objects-Bird.csv)、[预算和 TP](test-area-Bird.csv)、[连通域](test-components-Bird.csv)按类别分表。以 category、identity、method 连接。counts、maxima、areas 按视角 0–11 排列。cap、view_cap 只描述 A 的预算上限。Bcal 复用 B 排序，阈值统计单独存储。
- [人群与门控](test-population.csv)、[AP 恒等式](test-identity.csv)、[并列](test-ties.csv)、[损失与直算](test-diagnostics.csv)、[近邻](test-near.csv)、[背景](test-fp.csv)、[工作点](test-operating.csv)、[边缘](test-border.csv)、[区域](test-regions.csv)、[几何](test-geometry.csv)、[网格](test-grid.csv)。标签工作点仅作描述。
