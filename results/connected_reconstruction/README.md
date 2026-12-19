# TASK-017 连通重建归档

[冻结协议](../../instructions/TASK-017.md) · [执行报告](../../reports/TASK-017-CONNECTED-RECONSTRUCTION-REPORT.md)

- `freeze.json`：精确父提交、代码配置、冻结阈值/协议及历史绑定。
- `{probe,fit,calibration,development,test}-seal.json`：输入提交、配置摘要、输出 SHA-256、资源和阶段状态（仅实际封印的阶段存在）。
- `*-inputs.csv`、`*-replay.csv`、`*-cost.csv`：相对资产名、大小、SHA、重放误差和逐类成本。
- `*-views-{class}.csv` / `*-area-{class}.csv`：匿名物件 ID、视角、阈值切面面积及增删分母、TP/FP、域数、触边与零预算诊断。 `*-components-{class}.csv` 逐域记录是否与 P 相交及 TP/FP。
- `*-effects-{class}.csv` / `*-effects-macro.csv`：各方法或配对差、有效区间与胜负，不删除 bootstrap 未定义样本。开发仅正常集，不能估计缺陷召回。
- [test-attempt-failure.json](test-attempt-failure.json) 记录首次 E3 的失败位置和仓外日志 SHA；首次无 `test-seal.json`，无真实测试小表或科学裁决。
- 外部定位：`*-inputs.csv` 的逻辑根映射到命令行授权的历史 attempt 根或 targets 根；`*-seal.json.external` 的相对名映射到输出根下同名阶段目录。大图、掩膜、逐次 bootstrap 文件和设备路径不提交。

CPU 独立计数审计：在仓库根用既有环境运行 `python -B -m tools.attribution.connected_reconstruction_verify development`；第 2 次测试使用下方独立入口。小图验证：`python -B -m unittest discover -s tests/attribution -p test_connected_reconstruction.py`。小表能复核回归计数、连通上界、固定阈值及工作点、配对计数区间与裁决，但不能代替全像素分数/区域栅格从头重建 AP、AUPRO 或距离变换。

## 第二次 E3 · STOP_CONNECTED_AP

[恢复授权与命令](../../instructions/TASK-017-RECOVERY.md) · [预检](recovery/preflight.json) · [清单](recovery/manifest.json) · [唯一启动](recovery/launch.json) · [测试封印](recovery/test-seal.json)

1. 在仓库根执行 python -B -m tools.attribution.audit017，仅需 NumPy 和小表。逐阶段旧绑定及首轮日志证据另见清单。仓内摘要统一 LF，仓外按原字节。
2. 执行 python -B -m tools.attribution.check017_draws "$OUTPUT/test" 只读核对十份抽样和运行日志，使用 Python 3.11 或以上。每个数组第 0 项为点估计，其后 10,000 项为整件配对重抽。保持原始资产封闭。
3. [宏效应](recovery/test-effects-macro.csv)、[逐类示例](recovery/test-effects-Bird.csv)、[留一类](recovery/test-leave-class.csv)、[判据](recovery/test-decision.csv)、[合计](recovery/test-totals.csv)。比例用小数，adjusted_low/high 为 98.75% 区间，只有四项预登记 AP 主检验采用该校正。
4. [逐件](recovery/test-area-Bird.csv)、[逐视角](recovery/test-views-Bird.csv)、[逐域](recovery/test-components-Bird.csv)按类分表。P、J、I 及等面积 Q 身份不变。六带和灯数组在[机制表](recovery/test-mechanism.csv)，[近区](recovery/test-near.csv)、[冻结 P50](recovery/test-fixed-P50.csv)与[低误报工作点](recovery/test-operating.csv)分开解释。
5. [资源](recovery/test-cost.csv)、[输入摘要](recovery/test-inputs.csv)、[回放](recovery/test-replay.csv)、[分母](recovery/test-population.csv)、[AP 恒等](recovery/test-AP-identity.csv)与[损失分解](recovery/test-AP-loss.csv)。首次中断证据不属于第二次测试输出。
