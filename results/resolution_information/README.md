# TASK-012B · 证据索引

STOP_INPUT_INFORMATION_CLAIM/REVISE。已见十类 Pixel AP 为 R0 6.08013%、R1 13.27137%、R2 13.57390%。R2 对 R1 的校正区间跨零，无法确认额外输入细节的贡献。

[预登记](../../instructions/TASK-012B.md) · [完整报告](../../reports/TASK-012B-RESOLUTION-INFORMATION-REPORT.md) · [图片字节预检](../../tools/attribution/resolution_inventory.py) · [阶段入口](../../tools/attribution/resolution.py) · [只读核验](../../tools/attribution/verify_resolution.py)

- [冻结绑定](frozen.json) 记录原版代码、权重与 Git 对象。[原图索引回执](inventory.json) 按类绑定仓外 inventory2/*.jsonl，每行包含相对路径、大小、SHA-256、宽、高。首次预检失败保留在 inventory/failure.json。
- [探针](probes.csv) 及 [预算外推](budget.json)。先看 [fit](fit-seal.json)、[校准](calibration-seal.json)、[开发](development-seal.json)、[真实评价](test-seal.json) 四份封印。head 是运行前提交，outputs 为 LF 标准化 SHA-256，external 为 E:/date/task-012b/ 下相应 attempt 文件的原字节摘要。
- 四阶段各有 [inputs](test-inputs.csv) 及 [views](test-views.csv) 同名后缀表。后者每类每视角每支路一行，read_and_both_s 在两支间重复，不可重复累加。各支路 gamma 取自 [fit](fit-views.csv)。仓外 fit1 的特征按类、视角、方法存放，scores 数组轴为 R1/R2、物件、视角、格，R0 沿用[原资产索引](../conditional_tail/assets.json)。
- [校准阈值与来源](thresholds.json) · [校准逐件](calibration-objects.csv) · [校准风险](calibration-risk.csv) · [开发逐件](development-objects.csv) · [开发风险](development-risk.csv)。count 为原生格数，added/cleared 一律指共同 224 像素相对 R0 的新增与解除，即使汇总字段附于 patch 行。单方法 delta 以 R0 为参照。
- [测试人口及门控](test-population.csv) · [逐件](test-objects.csv) · [主表](test-effects.csv)。比例单位，差值前减后。low/high 为 95% 界，lower975/upper975 为 97.5% 界。空白代表未定义或不适用。test1 中 draws 轴为原点及 10,000 个抽样、R0/R1/R2、AP / PRO30 / PRO05 / 正常像素风险 / 正常格风险 / 拒绝式 AP。
- [损失与回归误差](test-diagnostics.csv) · [匹配召回误报](test-fp.csv) · [两套 FPR 预算](test-operating.csv) · [分尺度区域](test-regions.csv) · [格内与跨格](test-geometry.csv)。未定义的 large 行保留空值。
