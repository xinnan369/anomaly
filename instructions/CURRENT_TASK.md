# 当前任务

**当前（2026-12-25）：TASK-023A（#74）双口径事后补评已完成，待独立验收。** [任务快照](TASK-023A.md) · [完整报告](../reports/TASK-023A-MASK-SENSITIVITY.md) · [独立复算](../results/task023a_mask_sensitivity/audit/independent-final-numeric.json)。原 #71 仍为 PARTIAL / BLOCKED_MASK_SEMANTICS_MISMATCH，正式 score 0/1；本次独立事后评分 1/1，保留 P。 不重开原评分、不重跑模型、不追加基线；停在原 PR #73，等待项目负责人验收，不合并。以下为历次状态。

**TASK-020（#66）已按授权交付，只做封存小表事后复算，等待独立验收。** [协议](TASK-020.md) · [报告](../reports/TASK-020-PAIRING-ATTRIBUTION.md)。不得重跑任何旧阶段、合并或启动 TASK-021。

**历史：TASK-019 E3 已完成唯一一次执行，授权已用。** GO_PHASE_EFFICIENCY_EXPLORATORY。C20 宏 Pixel AP 15.92735%，同预算相对 B +0.32948 个百分点，8/10 类提高。仅已见数据探索，保留 P，已获第七次独立验收；#66 仅授权事后分析。 [回执](../results/complementary_phases/e3-v1/receipt.json) · [报告](../reports/TASK-019-COMPLEMENTARY-PHASES-REPORT.md)。不得重跑、合并草稿 PR #63。

[TASK-001](TASK-001.md) 已完成并验收通过（ACCEPTED）。

TASK-002 已有限例外验收通过（**ACCEPTED_WITH_EXCEPTION**）。七组 OFFICIAL_CLEAN、一组 OFFICIAL_FAILED、独立 NUMERICALLY_STABILIZED 和历史 RECOVERED_DEVIATION 保留。[执行报告](../reports/TASK-002-REPORT.md) · [合并提交](https://github.com/xinnan369/anomaly/commit/d1ddbb9d698114ccb616ad96c23565f7f2b1e275)

TASK-003 已验收（**ACCEPTED**）。四类冻结结果及消融证明了原型可复现，并记录了真实负结果。[报告](../reports/TASK-003-REPORT.md) · [已合并 PR #4](https://github.com/xinnan369/anomaly/pull/4)

TASK-004 已正式验收（**ACCEPTED_WITH_DOCUMENTED_HISTORICAL_EXCEPTION**）。负责人接受历史下载的事后处置。保留六类未核实事前审批的记载以及已有数据和成果。[验收日志](../docs/ACCEPTANCE_LOG.md) · [合并 PR #5](https://github.com/xinnan369/anomaly/pull/5)

**TASK-005 研究与文档收尾已验收。** 十二组官方基线通过冻结评价，十类 seed 42 的 100 条消融及 80 条配对区间已完成。12/12 官方产物通过完整性核验。独占时延因 GPU 被其他进程占用而阻塞。研究交付已获 ACCEPTED_WITH_EXCEPTION。[有限例外验收](https://github.com/xinnan369/anomaly/pull/6#pullrequestreview-6102320741) · [PR #6](https://github.com/xinnan369/anomaly/pull/6)

PR #6 仍开放，历史 CHANGES_REQUESTED 保留，正式审批和合并待完成。负责人于 2026-12-08 授权在隔离分支启动 TASK-006A。[后续任务登记](https://github.com/xinnan369/anomaly/issues/8)。新增实验资源下载 0 字节。[任务协议](TASK-005.md) · [执行报告](../reports/TASK-005-REPORT.md)

**TASK-006A 已获有限例外研究验收。** 按 Issue #8 完成现有资产可支持的 E0–E6 审计。可信子类别映射缺失，E1 与 E5 阻塞。[任务协议](TASK-006A.md)

**TASK-006B-LRI 已获研究验收。** 006A 研究交付已有限例外验收。缺陷 7/80 与正常伪 ROI 14/80 的稀释对照作为本轮证伪依据。正常开发与合成干预研究交付通过。完整协方差研发门槛未通过。PR #12、#10 与 #6 仍开放。[冻结协议](TASK-006B-LRI.md) · [负责人授权](https://github.com/xinnan369/anomaly/issues/11)

**TASK-007A 获 ACCEPTED_WITH_CLARIFICATION。** 固定循环路径停止；完整 A4 为 20 次 block，非递归分支 16 次。[验收](https://github.com/xinnan369/anomaly/pull/14#pullrequestreview-6254050392)

**TASK-007A2 已通过有限例外研究验收（ACCEPTED_WITH_EXCEPTION）。** P7 执行 STOP_PATH_P7。Top2 为开发性线索，P10 保留为普通路径对照。PR #16 保持开放草稿。文档收尾已独立验收，TASK-007B/C 未启动。[A2 收尾验收](https://github.com/xinnan369/anomaly/pull/16#pullrequestreview-6259879335)[协议](TASK-007A2.md) · [报告](../reports/TASK-007A2-REPORT.md) · [结果索引](../results/path_fusion/README.md) · [独立验收](https://github.com/xinnan369/anomaly/pull/16#pullrequestreview-6256040288)

**TASK-007A3 P0/P1 已获 ACCEPTED_WITH_CLARIFICATIONS。** 独立确认 BLOCKED_INDEPENDENT_CONFIRMATION，缺少可信子类映射。[验收](https://github.com/xinnan369/anomaly/pull/18#pullrequestreview-6262641862) · [预查报告](../reports/TASK-007A3-PRECHECK-REPORT.md)

**TASK-007A3-P2 独立研究验收为 ACCEPTED_WITH_EXCEPTION。STOP_P10_TOP2 / STOP_P10_LONG_DELTA。** PR #20 保持开放草稿。[P2 独立验收](https://github.com/xinnan369/anomaly/pull/20#pullrequestreview-6272175036)

**TASK-008B 已获 ACCEPTED_WITH_CLARIFICATIONS。** 原 VICR 科研决定为 REVISE。[008B 独立验收](https://github.com/xinnan369/anomaly/pull/22#pullrequestreview-6273649857)

**TASK-008C 已获 ACCEPTED_WITH_CLARIFICATIONS。** BLOCKED_ALIGNMENT 保留，H1/H2 未执行。[研究验收](https://github.com/xinnan369/anomaly/pull/24#pullrequestreview-6278567537) · [报告](../reports/TASK-008C-NRC-MECHANISM-REPORT.md)

**TASK-008C2。研究交付 ACCEPTED_WITH_EXCEPTION，科研决策 GO_NORMAL_MECHANISM。正式报告已验收。** [008C2 文档验收](https://github.com/xinnan369/anomaly/pull/26#pullrequestreview-6280345681) [独立研究审查](https://github.com/xinnan369/anomaly/pull/26#pullrequestreview-6279637965) H3 随后在 008C3 获授权并执行，独立确认仍为 BLOCKED_INDEPENDENT_CONFIRMATION，TASK-008D/E 未启动。[协议](TASK-008C2.md) · [执行报告](../reports/TASK-008C2-ST-NRC-REPORT.md)

**TASK-008C3。** ACCEPTED_WITH_EXCEPTION，维持 STOP_FULL_ST_NRC。T2 仅作实用参照。[研究验收](https://github.com/xinnan369/anomaly/pull/28#pullrequestreview-6309341790)（COMMENT，非 GitHub APPROVE）。 [任务协议](TASK-008C3.md) · [报告](../reports/TASK-008C3-ST-NRC-REAL-DEFECT-REPORT.md)

**TASK-009A。** [009A 研究验收](https://github.com/xinnan369/anomaly/pull/30#pullrequestreview-6309679121) ACCEPTED_WITH_CLARIFICATIONS，MIXED。ABC 数学损失主导，机制归因未定。[协议](TASK-009A.md) · [报告](../reports/TASK-009A-AP-DIAGNOSIS-REPORT.md) 保留全部旧 STOP、BLOCKED_ALIGNMENT 和 BLOCKED_INDEPENDENT_CONFIRMATION。未启动 008D/E 或 009C–D。

**TASK-009B。** [009B 验收](https://github.com/xinnan369/anomaly/pull/32#pullrequestreview-6309822644) ACCEPTED_PARTIAL / BLOCKED_C2_REGRESSION，维持 STOP_C6_STRUCTURAL_GATE。六类恒等于 raw，正向最多四类，H1/H2 未实测。[冻结协议](TASK-009B.md) · [报告](../reports/TASK-009B-SCORE-CALIBRATION-REPORT.md)

**TASK-009B2。** [009B2 研究验收](https://github.com/xinnan369/anomaly/pull/34#pullrequestreview-6309961659) ACCEPTED_WITH_CLARIFICATIONS / BASELINE_READY。原生回归及两项风险检查通过。[协议](TASK-009B2.md) · [报告](../reports/TASK-009B2-RAW-BASELINE-REPORT.md) 保留历史 STOP、BLOCKED_ALIGNMENT 和 BLOCKED_INDEPENDENT_CONFIRMATION。

TASK-010A。 STOP_NORMAL_RISK。L4 物件超阈率差的 95% 上界为 +6.67 个百分点，超过 +5 的限额。ACCEPTED_WITH_CLARIFICATIONS。同时保留 STOP_L4_STRUCTURAL_GATE。七类 L4 恒等 L2，最多三类严格正向，E3 NOT_RUN。[协议](TASK-010A.md) · [报告](../reports/TASK-010A-LOCAL-RESPONSE-REPORT.md) 保留全部历史 STOP 和阻塞决定。未启动 009C。

TASK-010B。 MIXED。十类均值块和最大值块粗化分别使宏 Pixel AP 下降 1.3118 和 3.1371 个百分点。前者未达到预设的 1.4232 点门槛，二者均有背景混杂。研究验收 ACCEPTED_WITH_CLARIFICATIONS / MIXED。[协议](TASK-010B.md) · [报告](../reports/TASK-010B-READOUT-DIAGNOSIS-REPORT.md) 保留 BLOCKED_ALIGNMENT 和 BLOCKED_INDEPENDENT_CONFIRMATION。

TASK-010C。 STOP_NORMAL_RISK，E3 NOT_RUN。Mavg 在 Holder 新增两件超阈，物件风险差 95% 上界 +6.67 个百分点，超过 +5 的限额。研究验收 ACCEPTED_WITH_CLARIFICATIONS。[协议](TASK-010C.md) · [报告](../reports/TASK-010C-LAYER-MATCHING-REPORT.md) 保留全部历史 STOP、BLOCKED_ALIGNMENT 和 BLOCKED_INDEPENDENT_CONFIRMATION。

TASK-011A。 RISK_GATE_AUDITED / THRESHOLD_SENSITIVE。三组历史风险区间复现，校准删件敏感范围均跨零。保留原停止决定，研究验收 ACCEPTED_WITH_CLARIFICATIONS。[协议](TASK-011A.md) · [报告](../reports/TASK-011A-RISK-IDENTIFIABILITY-REPORT.md) 不重跑历史候选，不修改阈值，不启动后续阶段。保留 BLOCKED_ALIGNMENT 和 BLOCKED_INDEPENDENT_CONFIRMATION。

**TASK-011B。** DECOUPLED_BASELINE_READY / GATE_COVERAGE_LIMITED。R0 漏检 94/499 件，十类宏物件召回 81.20%，宏区域覆盖 89.36%。[ACCEPTED_WITH_CLARIFICATIONS](https://github.com/xinnan369/anomaly/pull/44#pullrequestreview-6350357194)。[协议](TASK-011B.md) · [报告](../reports/TASK-011B-DECOUPLED-ENDPOINTS-REPORT.md) 保留原 STOP 和独立确认阻塞。不修改门控、不启动后续任务。

**TASK-012A。** STOP_CTLE。全样本 Pixel AP 从 6.08013% 到 6.08746%，四项主比较均未达标，三项护栏通过。 [协议](TASK-012A.md) · [报告](../reports/TASK-012A-CONDITIONAL-TAIL-REPORT.md) [ACCEPTED_WITH_CLARIFICATIONS](https://github.com/xinnan369/anomaly/pull/46#pullrequestreview-6363281782)。

**TASK-012B。** STOP_INPUT_INFORMATION_CLAIM/REVISE。已见十类 Pixel AP 为 R0 6.08013%、R1 13.27137%、R2 13.57390%。R2 对 R1 的校正区间跨零，无法确认额外输入细节的贡献。 [协议](TASK-012B.md) · [报告](../reports/TASK-012B-RESOLUTION-INFORMATION-REPORT.md) [ACCEPTED_WITH_CLARIFICATIONS](https://github.com/xinnan369/anomaly/pull/48#pullrequestreview-6383104563)。

**TASK-013。** STOP_MIISPR_AP。M5 的设计方差低于直接抽样，已见十类 Pixel AP 为 14.10944%，低于同预算 M2 的 15.59786%。 [协议](TASK-013.md) · [报告](../reports/TASK-013-MIISPR-REPORT.md) [ACCEPTED_WITH_CLARIFICATIONS](https://github.com/xinnan369/anomaly/pull/51#pullrequestreview-6411244754)。

**TASK-014。** GO_FIXED_AREA_EXPLORATORY。已见十类 P 的 Pixel AP 为 15.76569%，逐件报警面积与 A 恒等。相对简单阈值校准的实用优势未确立。 [协议](TASK-014.md) · [报告](../reports/TASK-014-FIXED-AREA-REPORT.md) [ACCEPTED_WITH_CLARIFICATIONS](https://github.com/xinnan369/anomaly/pull/53#pullrequestreview-6420871293)（项目负责人评论，未合并）。

**TASK-015。** STOP_BOUNDED_AREA_PRIMARY。C 对 Bcal 的宏召回 +0.66507 个百分点；C 对 P 的 Pixel AP 差 −0.14650，校正下界 −0.23980，未过 −0.20 非劣界。仅为已见集。[ACCEPTED_WITH_CLARIFICATIONS / STOP_BOUNDED_AREA_PRIMARY](https://github.com/xinnan369/anomaly/pull/55#pullrequestreview-6421715567)（含 50% 召回近邻背景勘误）。 [协议](TASK-015.md) · [报告](../reports/TASK-015-BOUNDED-AREA-REPORT.md) 不合并、不启动后续。

**TASK-016。** STOP_LOCAL_RANK。已见十类 J 相对 P 的 Pixel AP 增 +0.30607 个百分点（校正区间 [+0.07857,+0.49388]，8 类提升），未达 +0.50 点差门槛。逐视角面积恒等。 [协议](TASK-016.md) · [报告](../reports/TASK-016-PAIRED-LOCAL-CONTRAST-REPORT.md) 已验收，未合并。 [PR #57 项目负责人评论](https://github.com/xinnan369/anomaly/pull/57#pullrequestreview-6422111649)。

**TASK-017。** STOP_CONNECTED_AP。首次 BLOCKED_IMPLEMENTATION，获补充授权后第 2 次完成十类 699 件。R 的 Pixel AP 为 16.07755%，相对 P 增加 0.31187 个百分点，低于 +0.50 门槛，保留 P。 [恢复登记](TASK-017-RECOVERY.md) · [协议](TASK-017.md) · [报告](../reports/TASK-017-CONNECTED-RECONSTRUCTION-REPORT.md)。ACCEPTED · [验收 #59](https://github.com/xinnan369/anomaly/pull/59#pullrequestreview-6423043807)，不合并，不启动后续。

**TASK-018 历史结论。** 首次 BLOCKED_BASELINE_REGRESSION，唯一恢复授权已用尽。恢复后 fit 和校准通过，开发集 STOP_DEV_FRAGMENTATION（X 1,478 域，P 1,269 域，增加 16.47%）。E3 NOT_RUN，保留 P。[#61 最终验收](https://github.com/xinnan369/anomaly/pull/61#pullrequestreview-6427546371)为 ACCEPTED_WITH_CLARIFICATIONS，含[核心算法验证](../reports/TASK-018-CORE-VALIDATION.md)。[协议](TASK-018.md) · [报告](../reports/TASK-018-CONTEXT-MATCHING-REPORT.md) · [恢复记录](TASK-018-RECOVERY.md)。不重开 TASK-018。


## TASK-023 独立分支交付

按 [#71 冻结快照](TASK-023.md) 从已验收 020 基点分出，本项仅交付可独立复核部分：历史 B 及两个具有同口径档案的主流方法；S/14、PatchCore、AnomalyDINO 的真实部分前置条件未满足。[阻塞条件和恢复顺序](../results/backbones_baselines/runbook.md)。不改变任何共行任务状态。

## TASK-023 正常冻结补记（2026-12-23）

#71 的四个正常阶段已封存，见[版本化正常冻结](../results/backbones_baselines/normal-freeze.json)。本补记不启动 seen 或基线，不扩大原授权；仍按原 #71 一次性评价和预测/标签分离规则执行，不改 P。

## TASK-023 已见隔离阻塞补记（2026-12-23）

#71 的已见队列不得由此记录启动：两项合成隔离检查均失败，未进入真实预测或评分。冻结方案、原结果与其他任务均不变。[执行侧交付和下一轮验收条件](../results/backbones_baselines/baseline-remediation.md)。

## TASK-023 终态补记（2026-12-25）

[#71](https://github.com/xinnan369/anomaly/issues/71) 的 S-reg4 正常链和完整十类真实预测均独立验收；旧完整五类与恢复五类共 699 件/8,388 视角、60 个数组，唯一科学预测 1、恢复事件 1、旧五类重算 0。按负责人 [review](https://github.com/xinnan369/anomaly/pull/73#pullrequestreview-6504378725) 的评分前修订/权限验证和独立来源元数据计划均通过。真实原生标注源唯一前置尝试遇首个文件非二值条件，零物化；**BLOCKED_LABEL_AUTHORITY_NATIVE_NONBINARY**，不启动 formal labelprep/score（0/1、0/1）。其余5079源未知，不改口径、不复跑、不推理、不清理原封存，P 保留。等待本 PR 独立验收；非其他任务新授权。[终态状态](../results/backbones_baselines/terminal-stage-status.json)。


## TASK-023 最新停止指令（2026-12-25）

遵守[独立验收补充授权](https://github.com/xinnan369/anomaly/pull/73#issuecomment-8058375155)：全 5,080 原件格式审计及只读角色通过，灰度 L 编码兼容独立验证通过。唯一正式 labelprep 1/1 已消耗，历史掩膜核对未通过；**BLOCKED_MASK_SEMANTICS_MISMATCH**，formal score 0/1，严禁评分、重试、重新预测、修改阈值/插值或替代历史标签。本次记录仅指 #71，保留 P、原预测及失败证据，等待独立验收，不启动其他基线/任务。以[最新终态索引](../results/backbones_baselines/io-recovery-v1/native-gray-v2/latest-terminal-status.json)为准。
