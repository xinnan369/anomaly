# TASK-013 · MI-ISPR 证据索引

[协议](../../instructions/TASK-013.md) · [报告](../../reports/TASK-013-MIISPR-REPORT.md) · [执行入口](../../tools/attribution/miispr.py) · [估计量](../../tools/attribution/miispr_math.py) · [只读核验](../../tools/attribution/verify_miispr.py)

**STOP_MIISPR_AP，待独立验收。** 已见十类不构成独立确认。下列 CSV 的比率以小数存储，未定义项留空。

## 阶段与追溯

- [冻结配置](frozen.json)、[首次探针失败](probe1-failure.json)、[拟合绑定](fit-binding.json)、[恢复记录](recovery.json)、[预算](budget.json)。
- [探针](probe-seal.json) → [拟合](fit-seal.json) → [校准](calibration-seal.json) → [开发](development-seal.json) → [测试](test-seal.json)。每份记录中的 head 指执行输入提交。仓内文本按 LF 核验，仓外文件按原始字节核验 SHA-256，位于 `E:/date/task-013/<attempt>/`。
- [分组](assignments.csv) 按类别及视角编号列灯号，从 1 起算，视角编号乘 30 得角度。M2–M4 共用随机分组，M5 独立抽取均匀循环移位。各类如 [Bird](Bird-design.json) 从 0 编号，保存 64 个候选排列、损失、胜出排列及循环分组。同相位两灯的联合入样概率等于共同入样位移数除以 10。

## 表格

- [阈值](thresholds.json)、[开发风险](development-risk.csv)、[开发物件](development-objects.csv)。各阶段按前缀查找 `-variance.csv`、`-var-objects.csv`、`-lamp-Bird.csv` 等。方差表相位 0 汇总，1–3 分别为水平、垂直、对角。
- `-binding.csv`、`-sparse.csv`、`-cost.csv` 记录绑定、稀疏响应与成本。视角墙钟时间跨相位重复，只计一次。开发阶段仅后五类计时完整。
- [测试效应](test-effects.csv) 的 low/high 为 95% 区间，lower975 等为 97.5% 区间。[逐物件](test-objects-Bird.csv)按类分表。[配对 AP](paired-object-ap.csv) 只含 431 件有阳性掩膜的物件，差值为 M5 减 M2。
- [诊断](test-diagnostics.csv)、[近邻](test-near.csv)、[边缘](test-border.csv)、[几何](test-geometry.csv)、[总体](test-population.csv)、[工作点](test-operating.csv)、[误报](test-fp.csv)、[区域](test-regions.csv)。

## 仓外数组

按类别 c 及视角 j 定位 `{c}-{j}-lights.npz`，键 0–4 对应原相位、水平、垂直、对角、G。`{c}-{j}-{s}-node.npy` 依次保存 Yvar、resvar、benefit、direct、cv、balanced_direct、balanced_cv、m3、m4、balanced_sample_direct、m5、物件、y、x。

测试查阅 `{c}-native.npz`、`{c}-weights.npy`、`{c}-draws.npy`。原估计排在 10,000 次重采样前，方法顺序 M0–M5、G，指标顺序 AP、pro30、pro05、pixel、patch、rejection。
