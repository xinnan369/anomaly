# 研究进度

| 工作 | 状态 | 证据或交付物 |
| --- | --- | --- |
| 项目文档初始化 | 已完成文档准备 | [初始化执行记录](../reports/README.md#初始化执行记录) |
| TASK-001 数据集与实验协议审计（2026-11-19） | 已完成，项目负责人验收通过（ACCEPTED） | [审计报告](../reports/TASK-001-REPORT.md) · [验收记录](ACCEPTANCE_LOG.md) · [PR #1](https://github.com/xinnan369/anomaly/pull/1) |
| TASK-002 第一阶段（2026-11-19） | 独立验收通过（APPROVED） | [执行报告](../reports/TASK-002-REPORT.md) · [验收记录](ACCEPTANCE_LOG.md) |
| TASK-002 最终研究闭环（2026-11-23） | ACCEPTED_WITH_EXCEPTION / 有限例外验收通过。七组原版、一组原版故障、独立变体与历史续跑。 | [报告](../reports/TASK-002-REPORT.md) · [合并](https://github.com/xinnan369/anomaly/commit/d1ddbb9d698114ccb616ad96c23565f7f2b1e275) |
| TASK-003 VICAD-Syn 第一版 | ACCEPTED。四类原型及 Car 核心消融可核查，性能结论为真实负结果。 | [报告](../reports/TASK-003-REPORT.md) · [实验结果](../results/vicad_syn/README.md) |
| TASK-004 方法改进与严格验证 | ACCEPTED_WITH_DOCUMENTED_HISTORICAL_EXCEPTION。历史审计保留，已有成果继续使用。 | [执行报告](../reports/TASK-004-REPORT.md) · [预登记](../instructions/TASK-004.md) |
| TASK-005 完整基线和正式消融 | 十二组新增官方基线、100 条 seed 42 消融及 80 条新配对区间已完成。12/12 字节及身份核验通过。研究交付 ACCEPTED_WITH_EXCEPTION，独占时延未测。GitHub 正式审批和合并待完成。[有限例外验收](https://github.com/xinnan369/anomaly/pull/6#pullrequestreview-6102320741) | [执行报告](../reports/TASK-005-REPORT.md) · [结果索引](../results/comprehensive_evaluation/README.md) |
| TASK-006A 视角与光照机制审计 | 研究交付 ACCEPTED_WITH_EXCEPTION。E1/E5 受可信子类映射阻塞，E6 部分完成。 | [报告](../reports/TASK-006A-REPORT.md) |
| TASK-006B-LRI 联合残差统计 | 研究交付 ACCEPTED，完整协方差未达到门槛。 | [报告](../reports/TASK-006B-LRI-REPORT.md) |
| TASK-007A 冻结循环主干证伪 | 007A 获 ACCEPTED_WITH_CLARIFICATION，决策 STOP_FIXED_LOOP_DYNAMICS。完整 A4 为 20 次 block，单独 K2 和非递归联合各 16 次；旧全候选共享运行 28 次。 | [报告](../reports/TASK-007A-REPORT.md) · [门槛与回执](../results/looped_backbone/receipt.json) |
| TASK-007A2 表征路径与灯证据解耦 | 十类旧视角回归和新视角开发验证已完成，研究交付 ACCEPTED_WITH_EXCEPTION。P7 执行 STOP_PATH_P7。Top2 为开发性线索，P10 为普通路径对照。[独立验收](https://github.com/xinnan369/anomaly/pull/16#pullrequestreview-6256040288) | [报告](../reports/TASK-007A2-REPORT.md) · [结果](../results/path_fusion/README.md) |
| TASK-007A3 P0/P1 真实缺陷验证预查 | P0/P1 已获 ACCEPTED_WITH_CLARIFICATIONS，独立确认仍受阻。[P0/P1 独立验收](https://github.com/xinnan369/anomaly/pull/18#pullrequestreview-6262641862) | [报告](../reports/TASK-007A3-PRECHECK-REPORT.md) · [冻结配置](../results/generalization_audit/frozen.json) |
| TASK-007A3-P2 冻结真实缺陷探索评价 | 699 个已见物件、8,388 个视角、270 组合点完成。两项主门槛失败，研究交付 ACCEPTED_WITH_EXCEPTION。STOP_P10_TOP2 / STOP_P10_LONG_DELTA。[P2 独立验收](https://github.com/xinnan369/anomaly/pull/20#pullrequestreview-6272175036) | [执行报告](../reports/TASK-007A3-P2-REPORT.md) · [结果索引](../results/real_defect_evaluation/README.md) |
| TASK-008B VICR-AD v2 只读审计 | ACCEPTED_WITH_CLARIFICATIONS，REVISE。名义工况缓存完整，工况物理解释、配准和独立确认缺证。[008B 独立验收](https://github.com/xinnan369/anomaly/pull/22#pullrequestreview-6273649857) | [TASK-008B 报告](../reports/TASK-008B-FEASIBILITY-REPORT.md) |
| TASK-008C NRC-AD 正常前置门槛 | 十类固定配准审计完成，未达进入缓存检索的门槛。BLOCKED_ALIGNMENT，已获 ACCEPTED_WITH_CLARIFICATIONS。[验收](https://github.com/xinnan369/anomaly/pull/24#pullrequestreview-6278567537) | [执行报告](../reports/TASK-008C-NRC-MECHANISM-REPORT.md) |
| TASK-008C2 ST-NRC | 研究交付 ACCEPTED_WITH_EXCEPTION，GO_NORMAL_MECHANISM。正式报告已验收。[独立研究审查](https://github.com/xinnan369/anomaly/pull/26#pullrequestreview-6279637965) H3 随后在 008C3 执行，独立确认仍阻塞。 | [执行报告](../reports/TASK-008C2-ST-NRC-REPORT.md) |
| TASK-008C3 | ACCEPTED_WITH_EXCEPTION，维持 STOP_FULL_ST_NRC。T2 仅作实用参照。[研究验收](https://github.com/xinnan369/anomaly/pull/28#pullrequestreview-6309341790)（COMMENT，非 GitHub APPROVE）。 | [报告](../reports/TASK-008C3-ST-NRC-REAL-DEFECT-REPORT.md) |
| TASK-009A | TASK-009A · [009A 研究验收](https://github.com/xinnan369/anomaly/pull/30#pullrequestreview-6309679121) ACCEPTED_WITH_CLARIFICATIONS，MIXED。ABC 数学损失主导，机制归因未定。 | [报告](../reports/TASK-009A-AP-DIAGNOSIS-REPORT.md) |
| TASK-009B | [009B 验收](https://github.com/xinnan369/anomaly/pull/32#pullrequestreview-6309822644) ACCEPTED_PARTIAL / BLOCKED_C2_REGRESSION，维持 STOP_C6_STRUCTURAL_GATE。六类恒等于 raw，正向最多四类，H1/H2 未实测。 | [报告](../reports/TASK-009B-SCORE-CALIBRATION-REPORT.md) |
| TASK-009B2 | [009B2 研究验收](https://github.com/xinnan369/anomaly/pull/34#pullrequestreview-6309961659) ACCEPTED_WITH_CLARIFICATIONS / BASELINE_READY。原生回归及两项风险检查通过。正常归档 180/60/59 件。 | [报告](../reports/TASK-009B2-RAW-BASELINE-REPORT.md) |
| TASK-010A | STOP_NORMAL_RISK。L4 物件超阈率差的 95% 上界为 +6.67 个百分点，超过 +5 的限额。ACCEPTED_WITH_CLARIFICATIONS。同时保留 STOP_L4_STRUCTURAL_GATE。七类 L4 恒等 L2，最多三类严格正向，E3 NOT_RUN。 | [报告](../reports/TASK-010A-LOCAL-RESPONSE-REPORT.md) |
| TASK-010B | MIXED。十类均值块和最大值块粗化分别使宏 Pixel AP 下降 1.3118 和 3.1371 个百分点。前者未达到预设的 1.4232 点门槛，二者均有背景混杂。研究验收 ACCEPTED_WITH_CLARIFICATIONS / MIXED。 | [报告](../reports/TASK-010B-READOUT-DIAGNOSIS-REPORT.md) |
| TASK-010C | STOP_NORMAL_RISK，E3 NOT_RUN。Mavg 在 Holder 新增两件超阈，物件风险差 95% 上界 +6.67 个百分点，超过 +5 的限额。研究验收 ACCEPTED_WITH_CLARIFICATIONS。 | [报告](../reports/TASK-010C-LAYER-MATCHING-REPORT.md) |
| TASK-011A | RISK_GATE_AUDITED / THRESHOLD_SENSITIVE。三组历史风险区间复现，校准删件敏感范围均跨零。保留原停止决定，研究验收 ACCEPTED_WITH_CLARIFICATIONS。 | [报告](../reports/TASK-011A-RISK-IDENTIFIABILITY-REPORT.md) |
| TASK-011B | DECOUPLED_BASELINE_READY / GATE_COVERAGE_LIMITED。R0 漏检 94/499 件，十类宏物件召回 81.20%，宏区域覆盖 89.36%。[ACCEPTED_WITH_CLARIFICATIONS](https://github.com/xinnan369/anomaly/pull/44#pullrequestreview-6350357194)。 | [报告](../reports/TASK-011B-DECOUPLED-ENDPOINTS-REPORT.md) |
| TASK-012A | STOP_CTLE。全样本 Pixel AP 从 6.08013% 到 6.08746%，四项主比较均未达标，三项护栏通过。 [ACCEPTED_WITH_CLARIFICATIONS](https://github.com/xinnan369/anomaly/pull/46#pullrequestreview-6363281782)。 | [报告](../reports/TASK-012A-CONDITIONAL-TAIL-REPORT.md) |
| TASK-012B | STOP_INPUT_INFORMATION_CLAIM/REVISE。已见十类 Pixel AP 为 R0 6.08013%、R1 13.27137%、R2 13.57390%。R2 对 R1 的校正区间跨零，无法确认额外输入细节的贡献。 [ACCEPTED_WITH_CLARIFICATIONS](https://github.com/xinnan369/anomaly/pull/48#pullrequestreview-6383104563)。 | [报告](../reports/TASK-012B-RESOLUTION-INFORMATION-REPORT.md) |
| TASK-013 | STOP_MIISPR_AP。M5 的设计方差低于直接抽样，已见十类 Pixel AP 为 14.10944%，低于同预算 M2 的 15.59786%。 [ACCEPTED_WITH_CLARIFICATIONS](https://github.com/xinnan369/anomaly/pull/51#pullrequestreview-6411244754)。 | [报告](../reports/TASK-013-MIISPR-REPORT.md) |
| TASK-014 | GO_FIXED_AREA_EXPLORATORY。已见十类 P 的 Pixel AP 为 15.76569%，逐件报警面积与 A 恒等。相对简单阈值校准的实用优势未确立。 [ACCEPTED_WITH_CLARIFICATIONS](https://github.com/xinnan369/anomaly/pull/53#pullrequestreview-6420871293)。 | [报告](../reports/TASK-014-FIXED-AREA-REPORT.md) |
| TASK-015 | STOP_BOUNDED_AREA_PRIMARY。C 对 Bcal 的宏召回 +0.66507 个百分点；C 对 P 的 Pixel AP 差 −0.14650，校正下界 −0.23980，未过 −0.20 非劣界。仅为已见集，[ACCEPTED_WITH_CLARIFICATIONS / STOP_BOUNDED_AREA_PRIMARY](https://github.com/xinnan369/anomaly/pull/55#pullrequestreview-6421715567)。 | [报告](../reports/TASK-015-BOUNDED-AREA-REPORT.md) |
| TASK-016 | STOP_LOCAL_RANK。已见十类 J 相对 P 的 Pixel AP 增 +0.30607 个百分点（校正区间 [+0.07857,+0.49388]，8 类提升），未达 +0.50 点差门槛。逐视角面积恒等。 待独立验收。 | [报告](../reports/TASK-016-PAIRED-LOCAL-CONTRAST-REPORT.md) |
| TASK-017 | STOP_CONNECTED_AP。首次 BLOCKED_IMPLEMENTATION，获补充授权后第 2 次完成十类 699 件。R 的 Pixel AP 为 16.07755%，相对 P 增加 0.31187 个百分点，低于 +0.50 门槛，保留 P。 ACCEPTED · [验收 #59](https://github.com/xinnan369/anomaly/pull/59#pullrequestreview-6423043807)。 | [报告](../reports/TASK-017-CONNECTED-RECONSTRUCTION-REPORT.md) |
| TASK-018 | 首次 BLOCKED_BASELINE_REGRESSION 已归档。授权恢复后 fit、校准通过，开发集 STOP_DEV_FRAGMENTATION（X 1,478 域，P 1,269 域，增加 16.47%）。E3 NOT_RUN。保留 P。恢复技术归档获 ACCEPTED_WITH_CLARIFICATIONS，核心算法补充待复核。 | [报告](../reports/TASK-018-CONTEXT-MATCHING-REPORT.md) · [核心算法验证](../reports/TASK-018-CORE-VALIDATION.md) |

更新本页时记录变更日期、任务 ID、状态与可核查的报告链接。重要算法变更另记入[研究决策](RESEARCH_DECISIONS.md)。

## TASK-019 · 2026-12-20

首次云端资源及资产阻塞记录保留。本机 E0 核对 35 项绑定、390 个正常归档及 30 GiB 余盘门槛。登记入口 PASS，补充检查复现默认 CPU 直方图类型冲突和 CUDA 合成边界异常，状态 BLOCKED_IMPLEMENTATION。真实各阶段均 NOT_RUN。[报告](../reports/TASK-019-COMPLEMENTARY-PHASES-REPORT.md)

E0 整改：24/24 合成与工程检查通过，八格真实库复验未运行，维持禁止启动真实阶段。[版本回执](../results/complementary_phases/e0-revision/receipt.json)

第二轮 E0 已修复两个审计反例，28/28 项合成与工程检查通过。[官方库八格](../results/complementary_phases/e0-audit/metrics.json)全部 UNAVAILABLE。未测得 C20 的真实表现，等待独立验收。

2026-12-20 · 本机[官方库八组复验](../results/complementary_phases/e0-official-v3/metrics.json)覆盖 CPU 与 RTX 3090。原始通过 2/8，修订通过 0/8，BLOCKED_IMPLEMENTATION。修订 CPU 设备混用，CUDA 直方图长度不符。未进入真实阶段。

2026-12-20 · [接口 v4](../reports/TASK-019-COMPLEMENTARY-PHASES-REPORT.md) 实跑八格，原始 2/8，修订 4/8 通过。四组 strong 完成封印、评分和重抽。四组 ramp 在官方 .30 一致性检查停止。几何候选 8/8 仅属合成诊断。

2026-12-20 · [E0 v5](../reports/TASK-019-COMPLEMENTARY-PHASES-REPORT.md) CUDA 与 CPU 各 4 格完成评分、封印核对和配对重抽。主矩阵 160 次官方调用中 80 次 NaN，逐次证实零高度段。非恒等对照两种算法触发一致。真实阶段关闭。

2026-12-20 · [TASK-019](../reports/TASK-019-COMPLEMENTARY-PHASES-REPORT.md) 合成接入与 180/60/59 件正常回放各一次通过。P 1269 域，C20 1018 域。像素、物件报警率差的 95% 上界分别为 +0.029648、0 个百分点。止于 development，等待独立验收。

## 2026-12-21 · [TASK-019 E3 准备](../instructions/TASK-019-E3.md)

CPU 单测 18/18，扩展集 30/31，缺 ADEval。当前卷余量不足，E3 NOT_RUN，未创建正式 attempt。按原授权向具备历史资产的 CUDA 端交接。

## 2026-12-21 · [TASK-019 E3](../reports/TASK-019-COMPLEMENTARY-PHASES-REPORT.md)

GO_PHASE_EFFICIENCY_EXPLORATORY。C20 宏 Pixel AP 15.92735%，同预算相对 B +0.32948 个百分点，8/10 类提高。仅已见数据探索，保留 P，等待独立验收。 699 件，100 个方法类别组合，1,000,100 次官方积分。正常阶段 fit 预算已含 bridge，避免重复加总。

### TASK-020 · #66

完成一次已见数据的事后小表复算、独立审计和三幅矢量图。未访问原始测试资产，不追加 attempt，不启动 TASK-021。[报告](../reports/TASK-020-PAIRING-ATTRIBUTION.md)。


## TASK-022 · Eyecandies 六光照迁移

基于已验收 020 直接冻结，代码、清单、探针、独立预测与评分、合成审计、未测图表齐备；真实参考/校准/开发/评价 0/180、0/500、0/500、0/500。阻塞点为资产、完整性及许可，未占用其他计时设备。 [独立报告](../reports/TASK-022-EYECANDIES.md)。

2026-12-24：[十包运输及目录核对](../reports/TASK-022-CPU-PREPARATION.md)、[真实权重/合成输入 GPU 联调](../reports/TASK-022-LOCAL-CUDA-PREFLIGHT.md)通过。正常拟合、校准、开发、公开评分仍是 0/180、0/500、0/500、0/500。

2026-12-25：[180参考、500正常校准、500正常开发](../reports/TASK-022-PREPARATORY-NORMAL-RESULTS.md)十类预备执行完成；真实缺陷公测0/500。

2026-12-25：[正式边界和交接静态准备](../reports/TASK-022-FORMAL-BOUNDARY-HANDOFF-AUDIT.md)完成，73项正常工件与40库复核，无真实样本/公测访问；正式0/500。

2026-12-25：授权后正常-only隔离根66,000文件重新核验samefile，程序修订42项合成测试通过，正式回执待提交。

[正式正常移交独立核验](../reports/TASK-022-FORMAL-NORMAL-FREEZE.md)完成，63正式工件、73原工件、40银行/11000身份复核，无需重训。公测在该回执前0/500。

2026-12-25 [TASK-022 正式结果](../reports/TASK-022-FORMAL-EYECANDIES-RESULTS.md)：500/500正式预测封存、350/500正式评分；全部聚合据真实封存材料，PARTIAL。


## TASK-022 · 2026-12-25 同一固定快照事后补评（原冻结结果仍 PARTIAL）
原 [#70](https://github.com/xinnan369/anomaly/issues/70) 与原 [PR #72](https://github.com/xinnan369/anomaly/pull/72)：已接受原 500 件预测与七类评分/失败留证；经负责人委托的[独立验收及限定补评](https://github.com/xinnan369/anomaly/pull/72#issuecomment-8057987970)，仅 CPU 补评原缺失三类，原预测、七类分数和配对 draws 原字节保留。事后同一已见快照 10/10 类、500 件（260 正常/240 异常）；原数值判据 C12−B12 +0.30179 pp，97.5% 校正区间 [0.05413, 0.57382]、7/10 正向，C12−B24 −0.04134 pp，校正区间 [−0.16076, 0.06752]，两项事后数值门 PASS。原正式预登记实验仍为 PARTIAL，保留 P；非新盲测、非实测加速，也不证明最优配对优于随机平衡。已单独提交 [事后补评报告](../reports/TASK-022-POSTHOC-SNAPSHOT-RESULTS.md)；独立验收已复核数值，原 draft PR 不合并。
