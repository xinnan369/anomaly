# TASK-017 连通重建归档

[冻结协议](../../instructions/TASK-017.md) · [执行报告](../../reports/TASK-017-CONNECTED-RECONSTRUCTION-REPORT.md)

- `freeze.json`：精确父提交、代码配置、冻结阈值/协议及历史绑定。
- `{probe,fit,calibration,development,test}-seal.json`：输入提交、配置摘要、输出 SHA-256、资源和阶段状态（仅实际封印的阶段存在）。
- `*-inputs.csv`、`*-replay.csv`、`*-cost.csv`：相对资产名、大小、SHA、重放误差和逐类成本。
- `*-views-{class}.csv` / `*-area-{class}.csv`：匿名物件 ID、视角、阈值切面面积及增删分母、TP/FP、域数、触边与零预算诊断。 `*-components-{class}.csv` 逐域记录是否与 P 相交及 TP/FP。
- `*-effects-{class}.csv` / `*-effects-macro.csv`：各方法或配对差、有效区间与胜负，不删除 bootstrap 未定义样本。开发仅正常集，不能估计缺陷召回。
- [test-attempt-failure.json](test-attempt-failure.json) 记录唯一 E3 的失败位置和仓外日志 SHA；无 `test-seal.json`，无真实测试小表或科学裁决。
- 外部定位：`*-inputs.csv` 的逻辑根映射到命令行授权的历史 attempt 根或 targets 根；`*-seal.json.external` 的相对名映射到输出根下同名阶段目录。大图、掩膜、逐次 bootstrap 文件和设备路径不提交。

CPU 独立计数审计：在仓库根用既有环境运行 `python -B -m tools.attribution.connected_reconstruction_verify development`；若有测试封印，将参数改为 `test`。小图验证：`python -B -m unittest discover -s tests/attribution -p test_connected_reconstruction.py`。小表能复核回归计数、连通上界、固定阈值及工作点、配对计数区间与裁决，但不能代替全像素分数/区域栅格从头重建 AP、AUPRO 或距离变换。
