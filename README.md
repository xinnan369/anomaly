# VICAD-Syn

**2026-12-25 · [TASK-023A（#74）双口径事后补评已完成，待独立验收](reports/TASK-023A-MASK-SENSITIVITY.md)。** 同一批 699 件 ViT-S 封存预测，H/N 下 C20 相对同预算 B 的宏 Pixel AP 分别 +0.3071/+0.3524 pp，各 9/10 类改善；两口径的 C20−B40 均达到 −0.20 pp 非劣界但点估计略低。两项差中差的校正区间均含零，不证明等价。 原 #71 仍为 PARTIAL / BLOCKED_MASK_SEMANTICS_MISMATCH，正式 score 0/1；本次独立事后评分 1/1，保留 P。 [主差与差中差表](results/task023a_mask_sensitivity/tables/contrasts-and-did.csv)。

**2026-12-21 · [TASK-019 E3 单次评价](reports/TASK-019-COMPLEMENTARY-PHASES-REPORT.md)**　GO_PHASE_EFFICIENCY_EXPLORATORY。C20 宏 Pixel AP 15.92735%，同预算相对 B +0.32948 个百分点，8/10 类提高。仅已见数据探索，保留 P，等待独立验收。

VICAD-Syn 研究多视角、多光照条件下的工业视觉异常检测。项目拟使用 M²AD 数据集，重点审计并研究 M²AD-Synergy 协议。Car、Cube、Doll、Ring 是第一阶段候选类别，类别名称、可用样本与数据设置以官方发布为准。

基础模型候选为 DINOv2 ViT-B/14。光照条件化特征预测、双上下文预测稳定性、预测不确定性建模和可靠性加权异常融合均为**待验证的研究假设**。计划硬件为 NVIDIA RTX 3090 或 RTX 4090（均为 24 GB 显存），预计研究周期为 2～3 个月。现行投稿目标为 Pattern Recognition（PR）或 IEEE Transactions on Industrial Informatics（TII），可投稿性仍取决于后续证据。

## 当前状态

- **TASK-020（#66）配对机制与固定点误报拆分，等待独立验收。** 仅复算 TASK-019 封存小表，不重跑 E3；P 保留。[报告](reports/TASK-020-PAIRING-ATTRIBUTION.md)

- **TASK-019** 正常阶段已验收。[单次 E3 评价](results/complementary_phases/README.md)已完成，未达到相对 P 的晋级条件。

- **TASK-001 数据集与实验协议审计已完成并通过项目负责人验收（ACCEPTED）。** [审计报告](reports/TASK-001-REPORT.md) · [PR #1](https://github.com/xinnan369/anomaly/pull/1)
- **TASK-002 已有限例外验收（ACCEPTED_WITH_EXCEPTION）。** 七组原版通过，Dinomaly/Doll 原版故障和独立稳定版分别留存。RTX 4090 未实测。[报告](reports/TASK-002-REPORT.md) · [合并](https://github.com/xinnan369/anomaly/commit/d1ddbb9d698114ccb616ad96c23565f7f2b1e275)
- **TASK-003 已验收（ACCEPTED）。** VICAD-Syn v1 为可复现的研究原型，四类结果均低于可用原版基线。[报告](reports/TASK-003-REPORT.md) · [结果与图表](results/vicad_syn/README.md)

- **TASK-004 已有限例外验收（ACCEPTED_WITH_DOCUMENTED_HISTORICAL_EXCEPTION）。** 保留历史下载记录及事前审批未能核实的结论。[执行报告](reports/TASK-004-REPORT.md) · [历史审计](reports/TASK-004-DOWNLOAD-AUDIT.md)
- **TASK-005 的官方基线与 seed 42 消融已完成。** 十二组新增基线、十类 100 条消融及 80 条配对置信区间齐备。十二组完整性复核通过，研究交付为 **ACCEPTED_WITH_EXCEPTION**，接受独占 GPU 时延未测。GitHub 正式审批和合并待完成。[有限例外验收](https://github.com/xinnan369/anomaly/pull/6#pullrequestreview-6102320741) · [PR #6](https://github.com/xinnan369/anomaly/pull/6)。新增实验资源下载 0 字节。[任务协议](instructions/TASK-005.md) · [执行报告](reports/TASK-005-REPORT.md)

- **TASK-006A 机制审计已提交。** 十类既有数据完成视角与光照响应、原图可观测性及已存评分归因。子类迁移待可信映射。[报告](reports/TASK-006A-REPORT.md) · [结果索引](results/mechanism_audit/README.md)

- **TASK-006B-LRI 正常开发与合成证伪已交付。** 完整协方差未达到预登记收益门槛。[报告](reports/TASK-006B-LRI-REPORT.md) · [结果索引](results/lri_mechanism/README.md)

- **TASK-007A 已获研究验收。** 007A 获 ACCEPTED_WITH_CLARIFICATION，决策 STOP_FIXED_LOOP_DYNAMICS。完整 A4 为 20 次 block，单独 K2 和非递归联合各 16 次；旧全候选共享运行 28 次。 [报告](reports/TASK-007A-REPORT.md) · [结果与图表](results/looped_backbone/README.md)

- **TASK-007A2 研究交付已通过有限例外验收（ACCEPTED_WITH_EXCEPTION）。** P7 的核心主张执行 STOP_PATH_P7。Top2 仅保留为稀疏灯位合成干预的开发性线索，P10 保留为普通路径对照。[执行报告](reports/TASK-007A2-REPORT.md) · [结果与图表](results/path_fusion/README.md) · [独立验收](https://github.com/xinnan369/anomaly/pull/16#pullrequestreview-6256040288)

- **TASK-007A3 P0/P1 已获 ACCEPTED_WITH_CLARIFICATIONS。独立确认资产仍为 BLOCKED_INDEPENDENT_CONFIRMATION。** [P0/P1 独立验收](https://github.com/xinnan369/anomaly/pull/18#pullrequestreview-6262641862) [预查报告](reports/TASK-007A3-PRECHECK-REPORT.md) · [审计与冻结配置](results/generalization_audit/README.md)

- **TASK-007A3-P2 已获 ACCEPTED_WITH_EXCEPTION。STOP_P10_TOP2 / STOP_P10_LONG_DELTA。** 两项主 Pixel AP 门槛失败。[P2 独立验收](https://github.com/xinnan369/anomaly/pull/20#pullrequestreview-6272175036)[报告](reports/TASK-007A3-P2-REPORT.md) · [结果索引](results/real_defect_evaluation/README.md)

- **TASK-008B 只读审计已获 ACCEPTED_WITH_CLARIFICATIONS，原 VICR 方案科研决定为 REVISE。** [008B 独立验收](https://github.com/xinnan369/anomaly/pull/22#pullrequestreview-6273649857) 缓存可支撑待授权的正常机制原型，实际工况灯态、严格配准和独立确认缺证。VICR 仍为研究假设。[报告](reports/TASK-008B-FEASIBILITY-REPORT.md) · [证据](results/vicr_audit/README.md)

- **TASK-008C 工程交付已获 ACCEPTED_WITH_CLARIFICATIONS，科研状态 BLOCKED_ALIGNMENT。** NRC-AD 未进入正常拟合或开发评分。独立确认仍阻塞。[执行报告](reports/TASK-008C-NRC-MECHANISM-REPORT.md) · [证据](results/nrc_mechanism/README.md)

- **TASK-008C2 研究交付为 ACCEPTED_WITH_EXCEPTION，科研决策为 GO_NORMAL_MECHANISM。正式报告已验收。** [008C2 文档验收](https://github.com/xinnan369/anomaly/pull/26#pullrequestreview-6280345681) [独立研究审查](https://github.com/xinnan369/anomaly/pull/26#pullrequestreview-6279637965) H3 随后在 008C3 执行，独立确认仍阻塞。[执行报告](reports/TASK-008C2-ST-NRC-REPORT.md) · [证据](results/st_nrc_mechanism/README.md)

- **TASK-008C3** ACCEPTED_WITH_EXCEPTION，维持 STOP_FULL_ST_NRC。T2 仅作实用参照。[研究验收](https://github.com/xinnan369/anomaly/pull/28#pullrequestreview-6309341790)（COMMENT，非 GitHub APPROVE）。 [报告](reports/TASK-008C3-ST-NRC-REAL-DEFECT-REPORT.md)
- TASK-009A · [009A 研究验收](https://github.com/xinnan369/anomaly/pull/30#pullrequestreview-6309679121) ACCEPTED_WITH_CLARIFICATIONS，MIXED。ABC 数学损失主导，机制归因未定。[报告](reports/TASK-009A-AP-DIAGNOSIS-REPORT.md)
- TASK-009B · [009B 验收](https://github.com/xinnan369/anomaly/pull/32#pullrequestreview-6309822644) ACCEPTED_PARTIAL / BLOCKED_C2_REGRESSION，维持 STOP_C6_STRUCTURAL_GATE。六类恒等于 raw，正向最多四类，H1/H2 未实测。[报告](reports/TASK-009B-SCORE-CALIBRATION-REPORT.md)
- TASK-009B2 · [009B2 研究验收](https://github.com/xinnan369/anomaly/pull/34#pullrequestreview-6309961659) ACCEPTED_WITH_CLARIFICATIONS / BASELINE_READY。原生回归及两项风险检查通过。[报告](reports/TASK-009B2-RAW-BASELINE-REPORT.md)
- TASK-010A · STOP_NORMAL_RISK。L4 物件超阈率差的 95% 上界为 +6.67 个百分点，超过 +5 的限额。ACCEPTED_WITH_CLARIFICATIONS。同时保留 STOP_L4_STRUCTURAL_GATE。七类 L4 恒等 L2，最多三类严格正向，E3 NOT_RUN。[报告](reports/TASK-010A-LOCAL-RESPONSE-REPORT.md)
- TASK-010B · MIXED。十类均值块和最大值块粗化分别使宏 Pixel AP 下降 1.3118 和 3.1371 个百分点。前者未达到预设的 1.4232 点门槛，二者均有背景混杂。研究验收 ACCEPTED_WITH_CLARIFICATIONS / MIXED。[报告](reports/TASK-010B-READOUT-DIAGNOSIS-REPORT.md)
- TASK-010C · STOP_NORMAL_RISK，E3 NOT_RUN。Mavg 在 Holder 新增两件超阈，物件风险差 95% 上界 +6.67 个百分点，超过 +5 的限额。研究验收 ACCEPTED_WITH_CLARIFICATIONS。[报告](reports/TASK-010C-LAYER-MATCHING-REPORT.md)
- TASK-011A · RISK_GATE_AUDITED / THRESHOLD_SENSITIVE。三组历史风险区间复现，校准删件敏感范围均跨零。保留原停止决定，研究验收 ACCEPTED_WITH_CLARIFICATIONS。[报告](reports/TASK-011A-RISK-IDENTIFIABILITY-REPORT.md)
- TASK-011B · DECOUPLED_BASELINE_READY / GATE_COVERAGE_LIMITED。R0 漏检 94/499 件，十类宏物件召回 81.20%，宏区域覆盖 89.36%。[ACCEPTED_WITH_CLARIFICATIONS](https://github.com/xinnan369/anomaly/pull/44#pullrequestreview-6350357194)。[报告](reports/TASK-011B-DECOUPLED-ENDPOINTS-REPORT.md)
- TASK-012A · STOP_CTLE。全样本 Pixel AP 从 6.08013% 到 6.08746%，四项主比较均未达标，三项护栏通过。 [ACCEPTED_WITH_CLARIFICATIONS](https://github.com/xinnan369/anomaly/pull/46#pullrequestreview-6363281782)。[报告](reports/TASK-012A-CONDITIONAL-TAIL-REPORT.md)
- TASK-012B · STOP_INPUT_INFORMATION_CLAIM/REVISE。已见十类 Pixel AP 为 R0 6.08013%、R1 13.27137%、R2 13.57390%。R2 对 R1 的校正区间跨零，无法确认额外输入细节的贡献。 [ACCEPTED_WITH_CLARIFICATIONS](https://github.com/xinnan369/anomaly/pull/48#pullrequestreview-6383104563)。[报告](reports/TASK-012B-RESOLUTION-INFORMATION-REPORT.md)
- TASK-013 · STOP_MIISPR_AP。M5 的设计方差低于直接抽样，已见十类 Pixel AP 为 14.10944%，低于同预算 M2 的 15.59786%。 [ACCEPTED_WITH_CLARIFICATIONS](https://github.com/xinnan369/anomaly/pull/51#pullrequestreview-6411244754)。[报告](reports/TASK-013-MIISPR-REPORT.md)
- TASK-014 · GO_FIXED_AREA_EXPLORATORY。已见十类 P 的 Pixel AP 为 15.76569%，逐件报警面积与 A 恒等。相对简单阈值校准的实用优势未确立。 [ACCEPTED_WITH_CLARIFICATIONS](https://github.com/xinnan369/anomaly/pull/53#pullrequestreview-6420871293)。[报告](reports/TASK-014-FIXED-AREA-REPORT.md)
- TASK-015 · STOP_BOUNDED_AREA_PRIMARY。C 对 Bcal 的宏召回 +0.66507 个百分点；C 对 P 的 Pixel AP 差 −0.14650，校正下界 −0.23980，未过 −0.20 非劣界。仅为已见集，[ACCEPTED_WITH_CLARIFICATIONS / STOP_BOUNDED_AREA_PRIMARY](https://github.com/xinnan369/anomaly/pull/55#pullrequestreview-6421715567)。 [报告](reports/TASK-015-BOUNDED-AREA-REPORT.md)
- TASK-016 · STOP_LOCAL_RANK。已见十类 J 相对 P 的 Pixel AP 增 +0.30607 个百分点（校正区间 [+0.07857,+0.49388]，8 类提升），未达 +0.50 点差门槛。逐视角面积恒等。 待独立验收。[报告](reports/TASK-016-PAIRED-LOCAL-CONTRAST-REPORT.md)
- TASK-017 · STOP_CONNECTED_AP。首次 BLOCKED_IMPLEMENTATION，获补充授权后第 2 次完成十类 699 件。R 的 Pixel AP 为 16.07755%，相对 P 增加 0.31187 个百分点，低于 +0.50 门槛，保留 P。 ACCEPTED · [验收 #59](https://github.com/xinnan369/anomaly/pull/59#pullrequestreview-6423043807)。[报告](reports/TASK-017-CONNECTED-RECONSTRUCTION-REPORT.md)
- TASK-018 · 首次 BLOCKED_BASELINE_REGRESSION 已归档。授权恢复后 fit、校准通过，开发集 STOP_DEV_FRAGMENTATION（X 1,478 域，P 1,269 域，增加 16.47%）。E3 NOT_RUN。保留 P。恢复技术归档获 ACCEPTED_WITH_CLARIFICATIONS。补充复核的 +2.19178 个百分点属于历史 TASK-014 的 P 相对十灯基准 A（已见十类 699 件，宏 Pixel AP，逐件报警面积固定），不属于 TASK-018 的 X。 [报告](reports/TASK-018-CONTEXT-MATCHING-REPORT.md) · [核心算法验证](reports/TASK-018-CORE-VALIDATION.md)

## 项目文档

- [协作规则](AGENTS.md)
- [当前任务](instructions/CURRENT_TASK.md)
- [项目章程](docs/PROJECT_CHARTER.md)
- [研究进度](docs/RESEARCH_PROGRESS.md)
- [研究决策](docs/RESEARCH_DECISIONS.md)
- [验收记录](docs/ACCEPTANCE_LOG.md)
- [执行报告目录](reports/README.md)


## TASK-023：跨骨干与主流方法对照

历史 ViT-B 重算及同覆盖官方基线完成；ViT-S/14-reg4 正常与已见评价均未启动，不能宣称跨骨干有效。保留 P。[研究报告](reports/TASK-023-BACKBONES-BASELINES.md) · [可复核证据](results/backbones_baselines/README.md)。

## TASK-023 正常冻结补记（2026-12-23）

TASK-023 的 ViT-S 正常阶段已通过并[归档](reports/TASK-023-BACKBONES-BASELINES.md)：59 件正常开发品，C20/P 连通域 835/1,020，其余两项正常风险门也通过。尚无新缺陷评价；P 不变。

## TASK-023 已见隔离阻塞补记（2026-12-23）

TASK-023 已确认正常风险通过，但真实已见预测在输入隔离检查前置门停止（真实尝试为零），两项新增主流方法亦缺原生桥接。[报告及证据](reports/TASK-023-BACKBONES-BASELINES.md)。不是负性能结论，保留 P。

## TASK-023 终态补记（2026-12-25）

ViT-S 正常四阶段及全部十类真实已见预测已完成，699 件、8,388 视角、60 个数组独立审计 PASS。原一次预测＋一次获准物理断盘恢复，旧五类未重算。独立标注元数据计划通过，但首个真实原生标注文件在冻结二值来源检查失败，0/5,080 原件物化，其余未知；正式标签准备和评分仍为 0，状态 **PARTIAL / BLOCKED_LABEL_AUTHORITY_NATIVE_NONBINARY**。不能声称新骨干定位收益或科学负结果；P 保留。以[终态报告](reports/TASK-023-BACKBONES-BASELINES.md)和[状态索引](results/backbones_baselines/terminal-stage-status.json)更新本页此前阶段快照。未改其他任务、未合并。


## TASK-023 最新终态：历史掩膜口径未复现（2026-12-25）

**PARTIAL / BLOCKED_MASK_SEMANTICS_MISMATCH。** 先前的二值源阻塞已经在负责人委托的独立审查下解决为最小灰度兼容；5,080 个原生文件的原字节角色已独立核验，唯一正式标签准备运行 1/1，在预登记历史总体量门停止。实际正像素 282,328、八连通域 10,174、tiny 10,048，历史为 88,383、5,681、5,645。不是定位性能结果；ViT-S 十类预测封存保持，评分 0/1、所有新指标 NA，保留 P。独立源/输出两侧 10/10 类逐视角链与正式像素 SHA 全部相符，历史为 0/10；正式标签清单缺失，opaque/标签顺序未证。以[最新终态](results/backbones_baselines/io-recovery-v1/native-gray-v2/latest-terminal-status.json)和[报告](reports/TASK-023-BACKBONES-BASELINES.md)为准，前面记录为历史阶段快照。未重试、不改 NEAREST/OR、阈值或统计口径，不合并。
