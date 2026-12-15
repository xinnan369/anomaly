# TASK-011B 结果索引

[报告](../../reports/TASK-011B-DECOUPLED-ENDPOINTS-REPORT.md) · [协议](../../instructions/TASK-011B.md) · [计算代码](../../tools/attribution/decoupled.py) · [封印后检查](../../tools/attribution/check_decoupled.py)

**DECOUPLED_BASELINE_READY / GATE_COVERAGE_LIMITED**。所有比例按 0–1 存储。空白为分母缺失或不适用，valid 为有效抽样数。

- [冻结配置](frozen.json)绑定父版本 Git 对象，包括 [010B 的逐资产 SHA 与长度](../readout_diagnosis/assets.json)。[正常回归](normal.csv)列出阈值及其来源身份。[正常封印](normal-seal.json)和[测试封印](test-seal.json)分别绑定执行前提交、代码与输出。文本 SHA 按 LF 计算。仓外 E:/date/task-011b/t1 每类保存一份整数权重和一份重抽统计数组，字节数及 SHA 在测试封印 external 中。
- [总体](population.csv)与[逐件](objects.csv)使用原官方物件标签，identity 为历史哈希。margin 为原生峰均值减 R0 物件阈值。trigger=0 且 label=1 为漏检。nonempty 为非空视角数，all 是区域数，tiny、小型和大型分别为 <196、196–784 和 >784 像素。
- [混淆与漏检](confusion.csv)的 fn_empty、tp_empty 统计异常但没有阳性像素的物件，fn_nonempty、tp_nonempty 统计视角。normal_routed_pixels 是正常件上可能进入定位的像素量。
- [覆盖率](coverage.csv)的 fpr、recall 分别统计正常件、异常件触发比例。其余行按对象归属统计通过门控的视角、像素或区域占比。micro 汇总计数再除，macro 先按类计算再等权。宏行没有唯一的整数分子和分母。
- [定位指标](maps.csv)的 pro30、pro05 仅针对全样本。maximum_recall 为门控可达的最大像素召回，max_normal_fp 为全部放行像素都判阳性时的正常 FP。direct 和 max_error 为独立复算与历史回归最大误差。[配对区间](paired.csv)中 change 为拒绝式减全样本，跨方法差为 H5 减 H0。
- [逐类预算点](operating.csv)与[十类等权汇总](operating-macro.csv)按正常件全部像素或全体背景像素分别控制。strict_cut 为空时纳入全部触发件像素，all_admitted 统计这类情况的类别数。fraction 以全部像素为分母，recall 以全部阳性为分母，pro 对所有区域等权。预算仅用于离线评估。
- 混淆表和预算宏表由封印后检查脚本从小表派生，随最终提交保存。未提交原始图像、预测图、权重或大数组。
