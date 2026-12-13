# TASK-010C · 冻结多层空间近邻匹配的表征判别对照

**STOP_NORMAL_RISK，E3 NOT_RUN，完成待独立验收。** 主候选 Mavg 在正常开发集比 M8 新增两件物件超阈，均在 Holder。类别等权物件超阈率差为 +3.3333 个百分点，95% 区间上界 +6.6667，超过 +5 的限额。按[负责人指令](https://github.com/xinnan369/anomaly/issues/39)停止。未执行测试匹配和评价，不能判断多层组合对真实缺陷的 AP 或低误报区间覆盖是否改善。

[冻结任务](../instructions/TASK-010C.md) · [结果及摘要索引](../results/layer_matching/README.md) · [判定区间](../results/layer_matching/intervals.csv) · [两件变化明细](../results/layer_matching/changed-objects.csv)

## 1. 研究范围与阶段顺序

基于 [PR #38](https://github.com/xinnan369/anomaly/pull/38) 精确提交 `5ed6377aa79d9c1cb8a81acc4aa246567b31f60b`，工作分支 `codex/task-010c-layer-matching`。010B 的[研究验收](https://github.com/xinnan369/anomaly/pull/38#pullrequestreview-6319707460)为 ACCEPTED_WITH_CLARIFICATIONS / MIXED，GitHub COMMENT。010B 的分数图粗化对照没有充分区分空间信息和背景排序影响。本轮固定空间网格、参考物件、灯位与邻域，只比较缓存表征。普通多层匹配是强基线对照，未提出原创性主张。

|阶段|提交|实际执行|
|---|---|---|
|登记与字节预检|871070eb2a166293e57c6b6d77cc6c96ee77640c|仅文件字节、头和绑定|
|方法与统计冻结|a04816881daa0c87495cbb6bea43a8d30d4f9d5b|配置、代码、测试、输入核验记录|
|fit|2a51f27ac8f2d4c2628e9a6f4f64be4f9564bd0b|180 件，PASS|
|calibration|6092aa70b0c7d70c12c36ef99deac86cb5568ed7|60 件，PASS|
|development|f602ecbe3f0c56342842e7df450b5ed5fae70149|59 件，物件风险未过|
|test 和统计|无|NOT_RUN。未产生真实评价分数、抽样数组、分组诊断或新性能指标|

每阶段先核查干净工作树、冻结 Git 对象、前序已提交封印及输出哈希。测试 NPY 和目标文件仅做获准的字节核验，未解码测试特征、分数或掩膜。测试排序的实际内容、范数和首件 B8 回归属于未运行阶段。未运行统计分支也未获得真实数据端到端验证。

## 2. 输入和身份

复用固定发布 `05abc5d03167354a7ef98541236b5c0bd00abadf`。20 份 NPY 共 141,274,647,040 字节，逐文件完整 SHA-256、长度、FP16 小端 C 序头、上游封印、元数据、层顺序、编码器、权重、顺序摘要与既有登记一致。另核对 30 份正常归档、10 份测试目标及 120 对测试分数和视角回执。详见[核验记录](../results/layer_matching/audit.json)。

从固定 manifest 的实例目录哈希恢复身份。核验正常身份无交叉、三组并集与训练清单相等、所有训练记录正常，按身份、000–330 度每 30 度、01–10 灯和 16×16 行优先格读取。每类 18 fit、6 校准、6 开发，Dice 开发 5。每个 patch 768 维。FP16 转 FP32 逐格 L2 归一，299 件三层原范数范围 0.999652–1.000347，误差低于 .005。旧数据来源见 [008C2](TASK-008C2-ST-NRC-REPORT.md)、[008C3](TASK-008C3-ST-NRC-REAL-DEFECT-REPORT.md)、[009A](TASK-009A-AP-DIAGNOSIS-REPORT.md)和 [009B2](TASK-009B2-RAW-BASELINE-REPORT.md)。

## 3. 距离、归约和融合

每类、每视角、每层分别取 18 件 fit 在同格同灯的有序异件对平方距离中位数，设 γ = 0.05 × max(中位数, 10⁻⁶)。沿用 gamma_for 和 squared_distances。每一灯独立最小化 max(2−2qᵀr, 0) + γ‖u‖²，偏移为半径 1 的合法 3×3 位置，边界不环绕。fit 排除查询自身，剩 17 个参考，γ 仍用 18 件。校准和开发均用 18 参考。没有跨灯或跨层的共享身份约束。按原槽位分组先最小化再用 FP32 对十灯求均值，结果保存为 FP64。

M4、M12 分别新增两层匹配，M8 直接复用 008C2 的 raw 索引 2 和 diagnostics 第 28–37 列。三阶段每类首物件首视角共 30 次回归，B8 γ、逐灯值、raw 全部一致，排序和严格判定一致。全体归档和新增距离用 FP64 重算灯均值时最大差 1.67×10⁻⁷ 以下，符合 2×10⁻⁶ 容差。未以重算值替换 M8。

唯一主候选 Mavg = (M4 + M8 + M12)/3。尺度对照 Mscale = s8 × mean(Mb/sb)。每类每层先取各件各视角 256 格均值，再对 216 个值取中位数，下限 10⁻⁶。所有视角共享。M4、M8、M12 的十类尺度范围分别为 0.00943–0.04089、0.02221–0.09286、0.04137–0.16144。原始数值量级不同，等权并不保证各层对峰值影响相等。固定任一单层后，另两层距离仍可改变 Mavg，协议没有令它们的和恒等于两倍该单层的约束。因此没有可证明的四类结构恒等。判断依据是公式，不依赖有限样本上的近似相等。

## 4. 阈值与开发集结果

每件 3,072 格用 higher 分位数取 P99，再取每类 6 件校准值的最大值。物件分数为 12 个视角各自峰值的均值，阈值为校准最大值。新方法按视角顺序 FP64 累加。M8 保留完整方法维的 max、mean 后取索引 2，继承 009B2 R0 阈值。119 件校准及开发物件的 M8 分数、P99、超阈格数、物件布尔与历史逐件一致。全部方法只按严格大于计数。六件校准不能保证名义误报率。

|方法|开发超阈格数|格超阈宏率|超阈件数|物件宏率|相对 M8 新增/解除件数|
|---|---:|---:|---:|---:|---:|
|M4|644|0.3530%|9|15.0000%|7 / 4|
|M8|739|0.4042%|6|10.0000%|0 / 0|
|M12|704|0.3841%|4|6.6667%|1 / 3|
|Mavg|690|0.3762%|8|13.3333%|2 / 0|
|Mscale|678|0.3701%|10|16.6667%|4 / 0|

件数和格数为合计，宏率对十类等权。每类按 seed 420104 的字母序子流做 10,000 次整件配对多项抽样，所有视角和位置共用物件权重，类别等权后取线性分位数。Mavg 相对 M8 的两项预定风险如下。

|差值，百分点|点估计|95% 区间|上界要求|判断|
|---|---:|---:|---:|---|
|格超阈率|−0.027995|−0.070204 至 +0.014214|≤ +1|通过|
|物件超阈率|+3.333333|0 至 +6.666667|≤ +5|停止|

Mavg 新增 191 个超阈格，解除 240 个。整体格数下降，但峰均值使用每个视角的极大值，两个风险口径可以不同。Holder 从 1/6 增至 3/6，其余九类物件判定不变。两件的 M8 分数为 0.199063、0.208238，均低于 0.217512。Mavg 分数为 0.174755、0.187398，均高于自身阈值 0.174058。第一件在 M4 也超阈，第二件在 M4 和 M12 均超阈。两件在 Mscale 仍超阈。不能从两例确定因果机制。区间上界越限意味着没有满足安全条件，不等同于证明总体误报必然上升。没有改用件数较少的 M12 或剔除 Holder。

## 5. 历史背景与推断限制

下表只摘录已发布的 [P2 报告](TASK-007A3-P2-REPORT.md)、[010B 报告](TASK-010B-READOUT-DIAGNOSIS-REPORT.md)和 009A 报告，百分数。未重读测试分数。所有 699 件均已见。训练规模、灯位融合、可训练参数、参考数量和计算量不等，不能据此给本轮未评价的候选排序。

|历史方法|类别数|Pixel AP|AUPRO .05|
|---|---:|---:|---:|
|raw T2 主参照|10|6.080133|73.533186|
|旧 z T2 次参照|10|3.919642|本表未摘录|
|B2 正常原型|10|1.254|39.983|
|B6 冻结改进版|10|1.841|46.677|
|INP-Former|10|8.926536|69.057875|
|原版 Dinomaly|9|5.493|74.731|
|Dinomaly-stabilized，仅 Doll|1|23.520|67.672|

原版 Doll 仍为 OFFICIAL_FAILED，稳定变体独立。原有低 FPR 定位护栏保留。E3 的 seed 420105、三主 AP 比较、O/I-AUROC、AUPRO、正常风险和分组诊断未执行。没有证据宣称多层互补有效，也无法据此否定所有层间互补。保留 010A STOP_NORMAL_RISK / STOP_L4_STRUCTURAL_GATE 与 E3 NOT_RUN，009B BLOCKED_C2_REGRESSION / STOP_C6_STRUCTURAL_GATE、008C3 STOP_FULL_ST_NRC、其他历史停止、BLOCKED_ALIGNMENT 及 BLOCKED_INDEPENDENT_CONFIRMATION。

## 6. 资源和复核

Windows Python 3.13.2、NumPy 2.3.5，OPENBLAS_NUM_THREADS 和 OMP_NUM_THREADS 均为 4，64 patch 分块。CPU 按类、层、视角分批处理。每层每视角 18 件 FP32 参考约 135 MiB，fit 留一后约 127.5 MiB。三阶段 M4 和 M12 分别耗时约 1,799 和 1,809 秒，M8 约 122 秒，仅含读取、校验及抽查等层内工作，未做全量重匹配。多层有额外访存和计算成本。

|阶段|秒|进程峰值字节|读取字节|写入字节|
|---|---:|---:|---:|---:|
|预检|243.48|52981760|142128555404|604|
|fit|2061.40|571138048|332037776|66547138|
|校准|841.06|554012672|184859839|22325723|
|开发|837.06|557899776|178419237|22526824|

表中为写入各封印之前的进程 IO 快照，不含内存映射全部物理读盘。预检回执写完后进程写入计数为 67,135 字节。开发结束最低余盘 342,993,666,048 字节，计入结果目录的新增量约 112 MB。匹配未使用 GPU，未测整机峰值或独占显存。新增实验下载 0 字节，未安装依赖、训练、提取特征、运行模型前向或执行 448 试验。

首次 Windows 测试按模块名误导入同名第三方 tests 包，报 ModuleNotFoundError，并提示重置 Ultralytics settings.json。改用限定目录发现，未再修改该设置。7 项新增匹配测试通过，WSL2 下既有 13 项 AP、几何和重抽回归通过。无匹配失败重试。[封印后检查](../tools/attribution/check_layers.py)核对 130 个仓外文件，按排序索引复算 P99 并从物件事件及相同抽样权重独立重算 22 组区间，最大差值为 0。仅验证正常阶段。

## 7. 复算和停止

下列为原运行命令。仅供复核，原目录保持只读。完整复现需在相应历史提交和未占用输出路径上分阶段运行，每阶段按顺序提交封印，前序结果必须为 PASS。输出路径和 SHA 见[索引](../results/layer_matching/README.md)。

```powershell
$env:OPENBLAS_NUM_THREADS='4'
$env:OMP_NUM_THREADS='4'
py -3.13 -B -m tools.attribution.layer_assets
py -3.13 -B -m unittest discover -s tests/attribution -p test_layer_match.py -v
wsl -d Ubuntu-22.04 --exec env OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 /home/xinnan/.local/venvs/vicad-task-002-stage2/bin/python -B -u -m unittest -v tools.attribution.test_readout tests.attribution.test_ap_diagnosis tests.attribution.test_p2_statistics
py -3.13 -B -m tools.attribution.layer_match fit fit1
# 提交 fit 封印
py -3.13 -B -m tools.attribution.layer_match calibration calibration1
# 提交 calibration 封印
py -3.13 -B -m tools.attribution.layer_match development development1
# 提交 development 封印，STOP_NORMAL_RISK
py -3.13 -B -m tools.attribution.check_layers
```

仅交付独立 stacked draft PR 等待研究验收。未合并父分支或本分支，未授权后续任务。
