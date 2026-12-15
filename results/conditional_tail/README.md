# TASK-012A 证据索引

[协议](../../instructions/TASK-012A.md) · [报告和复算命令](../../reports/TASK-012A-CONDITIONAL-TAIL-REPORT.md) · [计算入口](../../tools/attribution/ctle.py) · [只读核验](../../tools/attribution/verify_ctle.py)

STOP_CTLE。全样本 Pixel AP 从 6.08013% 到 6.08746%，四项主比较均未达标，三项护栏通过。

- [冻结配置和 Git 绑定](frozen.json) · [280 个输入文件的大小和哈希](assets.json)。正常包按文件名定位，测试包按相对路径定位。根目录见入口常量 N、T。
- [fit](fit-seal.json) → [校准](calibration-seal.json) → [开发](development-seal.json) → [测试](test-seal.json)。各封印记录输入提交、环境、资源、输出文件 LF 规范化 SHA-256 和外部字节哈希。仓外 `E:/date/task-012a/<attempt>/` 保存 fit 字典、整件权重和统计抽样数组。
- 各阶段同前缀的 [inputs](test-inputs.csv) 记录件数、灯均值误差和原始参考数。[ranks](test-ranks.csv) 按合法邻域统计双向查询次数 n、真实与置换的各 k 平均秩、真实查询的 F/G 并列率与上饱和率。[scores](test-scores.csv) 列分数、保护因子和与 C4 相等的比例。
- [校准阈值和来源](thresholds.json) · [校准逐件](calibration-objects.csv) · [校准风险](calibration-risk.csv) · [开发逐件](development-objects.csv) · [开发风险](development-risk.csv)。风险差均相对 C0。
- [测试人口和门控](test-population.csv) · [逐件](test-objects.csv) · [逐类、十类宏平均及去 Doll](test-effects.csv)。数值按比例存放。差值按 C4 减对照，low/high 为 95% 界，lower9875/upper9875 为 98.75% 界。passed 留空代表未用于决策。draws 数组依次为原点和 10,000 次抽样、C0 至 C4、AP / PRO30 / PRO05 / 正常像素风险 / 正常格风险 / 拒绝式 AP。
- [AP 损失分解及回归误差](test-diagnostics.csv) · [匹配召回误报](test-fp.csv) · [两套预算](test-operating.csv) · [区域尺度覆盖](test-regions.csv)。无定义值和未安排的交叉核验留空。
