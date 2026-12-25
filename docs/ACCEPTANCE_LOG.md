# 验收记录

| 日期 | 交付 | 自检范围 | 验收状态 |
| --- | --- | --- | --- |
| 2026-11-19 | VICAD-Syn 文档初始化 | 文件清单、Markdown 内容与相对链接、Git 差异空白检查 | 待项目负责人验收 |
| 2026-11-19 | TASK-001 初审 | 十章节和 12 项核查基本合格。审查要求补齐脚本、复跑证据、逐类计数和状态更新。[初审意见](https://github.com/xinnan369/anomaly/pull/1#pullrequestreview-5969795350) | CHANGES_REQUESTED |
| 2026-11-19 | TASK-001 初审整改 | [整改报告](../reports/TASK-001-REPORT.md)及[复跑日志](../reports/evidence/TASK-001/test-log.txt)已提交至[原 PR #1](https://github.com/xinnan369/anomaly/pull/1)，待独立复查。 | CHANGES REQUESTED - AWAITING RE-REVIEW |
| 2026-11-19 | TASK-001 最终验收 | 项目负责人正式验收通过。PR #1 已合入 `main`，合并提交为 `d2da56c11fef084f47b90b201b0f905ec8e29c3e`。未解决事项继续记录于审计报告第 9 节。[审计报告](../reports/TASK-001-REPORT.md) · [PR #1](https://github.com/xinnan369/anomaly/pull/1) · [合并提交](https://github.com/xinnan369/anomaly/commit/d2da56c11fef084f47b90b201b0f905ec8e29c3e) | ACCEPTED |
| 2026-11-19 | TASK-002 第一阶段 | WSL2 环境固化、RTX 3090 CUDA 环境、Car/Dinomaly 单步训练、留出正常实例推理及 ADEval CUDA 合成测试。验收提交 `90fe550c28d00191ac67c0739d6097b6472fdc4b`，Review ID `5970938786`。[审查记录](https://github.com/xinnan369/anomaly/pull/2#pullrequestreview-5970938786) · [执行报告与待办](../reports/TASK-002-REPORT.md) | TASK-002 第一阶段：独立验收通过（APPROVED）。任务整体尚未完成，PR #2 保持开放。 |
| 2026-11-19 | TASK-002 第二阶段执行记录 | 空环境重装、RTX 3090 两种基线单步更新和留出正常实例推理、ADEval CUDA 合成测试，以及固定发布清单复核。[第二阶段记录](../reports/TASK-002-REPORT.md#第二阶段执行记录) · [PR #2](https://github.com/xinnan369/anomaly/pull/2) | PARTIAL。正式实验及可视化待完成，尚未申请第二阶段独立验收。 |
| 2026-11-19 | TASK-002 第二阶段审查及整改 | Review `5974527521` 要求修复物件身份和重复输出分组，验证冻结检查点，完成 Car/Dinomaly 闭环后再推进七组。身份和检查点回归通过，正式训练已启动。[审查](https://github.com/xinnan369/anomaly/pull/2#pullrequestreview-5974527521) · [整改证据](../reports/TASK-002-REPORT.md#第二阶段审查整改与正式实验) | CHANGES_REQUESTED。整改交付仍为 PARTIAL，等待完整实验证据。 |
| 2026-11-22 | TASK-002 第二阶段正式结果交付 | 四类归档凭据、8 组 100 epoch 与冻结检查点评价、指标和诊断、Doll 恢复记录、图表及发布材料已自检。[最终报告](../reports/TASK-002-REPORT.md#第二阶段最终结果) · [PR #2](https://github.com/xinnan369/anomaly/pull/2) | AWAITING RE-REVIEW。第二阶段实验交付完成，独立验收待复查。 |
| 2026-11-22 | TASK-002 最终整改审查 | [Review 6009448364](https://github.com/xinnan369/anomaly/pull/2#pullrequestreview-6009448364) 对提交 `f224a27e8020c0d98100acd082196846f1cc761b` 要求 Dinomaly/Doll 新连续运行、冻结复评和八组验证。 | CHANGES_REQUESTED。 |
| 2026-11-22 | TASK-002 最终整改交付 | 7/8 组连续训练和冻结评价有通过记录，最终整改存在阻塞。[报告](../reports/TASK-002-REPORT.md#第二阶段最终结果) · [核验 JSON](../results/baselines/metrics/verification.json) · [PR #2](https://github.com/xinnan369/anomaly/pull/2) | PARTIAL。 |
| 2026-11-22 | TASK-002 最终研究审查 | [Review 6011031984](https://github.com/xinnan369/anomaly/pull/2#pullrequestreview-6011031984) 接受七组和故障证据作为阶段成果，要求验证零分母来源并单独运行稳定性变体。 | CHANGES_REQUESTED。 |
| 2026-11-23 | TASK-002 最终研究交付 | 七组原版已复核，原版 Dinomaly/Doll 保留故障结论，稳定版完成冻结评价及复评。[报告](../reports/TASK-002-REPORT.md#第二阶段最终结果) · [PR #2](https://github.com/xinnan369/anomaly/pull/2) | 实验完成，待独立验收。 |
| 2026-11-23 | TASK-002 最终验收与合并 | 七组 OFFICIAL_CLEAN、Dinomaly/Doll 原版 OFFICIAL_FAILED、Dinomaly-stabilized NUMERICALLY_STABILIZED、历史 RECOVERED_DEVIATION。普通 merge 与当时 main 为 d1ddbb9d698114ccb616ad96c23565f7f2b1e275。[Review 6018691109](https://github.com/xinnan369/anomaly/pull/2#pullrequestreview-6018691109) · [合并提交](https://github.com/xinnan369/anomaly/commit/d1ddbb9d698114ccb616ad96c23565f7f2b1e275) | ACCEPTED_WITH_EXCEPTION / 有限例外验收通过。 |
| 2026-11-23 | TASK-003 执行交付 | 4/4 类正式结果通过，Car 核心消融 A0–A4 完成。[执行报告](../reports/TASK-003-REPORT.md) · [独立核验材料](../results/vicad_syn/evidence/verification.json) | 实验完成，待独立验收。 |
| 2026-11-23 | TASK-003 验收与合并 | 验收报告与原型可复现性。四类及 Car 消融为真实负结果。普通合并为 `498d99652d3153f50a3113c7a8b363d088449c56`。[审查](https://github.com/xinnan369/anomaly/pull/4#pullrequestreview-6022362483) · [PR #4](https://github.com/xinnan369/anomaly/pull/4) | ACCEPTED |
| 2026-11-24 | TASK-004 执行交付 | 已验收 v1 四类指标复评通过。24 项开发配置和冻结回执通过。已见类别 4/4，独立确认 6/6。[报告](../reports/TASK-004-REPORT.md) · [PR #5](https://github.com/xinnan369/anomaly/pull/5) | 待独立验收 |
| 2026-11-24 | TASK-004 审查整改 | Review 6033672223 对研究实验阶段作出通过判断，要求整改下载合规及补强证据。已提交强制审批、六类历史核查及 44 条离线复评。事前审批未能核实。 [审查](https://github.com/xinnan369/anomaly/pull/5#pullrequestreview-6033672223) · [历史下载审计](../reports/TASK-004-DOWNLOAD-AUDIT.md) | 待独立复验及负责人决定 |
| 2026-11-24 | TASK-004 最终验收 | 负责人接受历史下载的事后处置，保留已有数据和实验成果。六类事前审批仍未能核实。已批准 HEAD `6131d278bf104196613f6e00f3c400c01b2eb8f8`，普通合并 `f67b451683982e3632d45d8511dee7caec2a6732`。[Review 6038575784](https://github.com/xinnan369/anomaly/pull/5#pullrequestreview-6038575784) · [合并提交](https://github.com/xinnan369/anomaly/commit/f67b451683982e3632d45d8511dee7caec2a6732) | ACCEPTED_WITH_DOCUMENTED_HISTORICAL_EXCEPTION |
| 2026-11-24 | TASK-005 预登记与分阶段交付 | 获准启动零新增下载任务，待实测结果齐备和独立验收。[任务协议](../instructions/TASK-005.md) | PARTIAL |
| 2026-11-29 | TASK-005 结果补充 | 十二组官方基线及十类 seed 42 消融、物件级区间齐备。受控时延待测。历史中断与文件保留。[执行报告](../reports/TASK-005-REPORT.md) · [PR #6](https://github.com/xinnan369/anomaly/pull/6) | 实验齐备，整体验收待定 |

| 2026-11-29 | TASK-005 最终验收申请 | 十二组官方原始及融合数组、检查点与配置核验通过，逐类别复核两模型的身份、标签与掩膜。已审计实际有效参数、优化器与存储成本。独占计时受共享 GPU 阻塞。[核验回执](../results/comprehensive_evaluation/evidence/official-verification.json) · [阻塞记录](../results/comprehensive_evaluation/evidence/gpu-exclusivity.json) · [PR #6](https://github.com/xinnan369/anomaly/pull/6) | 待最终独立验收，含已记录的独占时延阻塞。 |
| 2026-11-29 | TASK-005 最终研究验收 | 冻结实验提交 `18deedcab43895bfedc6f865bd93ec7309a2231d` 的交付通过，接受独占 GPU 时延未测。由 PR 作者账号以 COMMENT 记录。[有限例外验收](https://github.com/xinnan369/anomaly/pull/6#pullrequestreview-6102320741) | ACCEPTED_WITH_EXCEPTION |
| 2026-12-08 | TASK-005 文档收尾 | PR #6 保持开放。历史 CHANGES_REQUESTED 保留，正式 APPROVE 与合并待完成。Issue #8 等待前置结项。[历史变更请求](https://github.com/xinnan369/anomaly/pull/6#pullrequestreview-6039208218) · [负责人结项协调](https://github.com/xinnan369/anomaly/pull/6#issuecomment-7437364424) | 研究验收通过（含例外），GitHub 流程待完成。 |
| 2026-12-08 | TASK-006A 执行交付 | 依据 Issue #8 从 TASK-005 验收提交创建独立分支，完成可执行机制审计，记录子类别及 B4 等预算校准的证据缺口。[报告](../reports/TASK-006A-REPORT.md) | 待独立验收。 |

| 2026-12-08 | TASK-006A 有限例外验收 | E1/E5 缺少可信子类映射，E6 部分完成。稀释事件在缺陷为 7/80，正常伪 ROI 为 14/80。研究验收以 COMMENT 记录。[验收](https://github.com/xinnan369/anomaly/pull/10#pullrequestreview-6239994473) | ACCEPTED_WITH_EXCEPTION |
| 2026-12-08 | TASK-006B-LRI 正式交付 | 正常开发、合成干预、阶段门槛和全部对照已记录。[报告](../reports/TASK-006B-LRI-REPORT.md) | 待独立验收。 |

| 2026-12-08 | TASK-006B-LRI 科研验收 | 研究交付通过，完整协方差研发门槛 FAIL，决策 STOP_FULL_COVARIANCE。以 COMMENT 记录。[验收](https://github.com/xinnan369/anomaly/pull/12#pullrequestreview-6240550483) | ACCEPTED |
| 2026-12-09 | TASK-007A 执行交付 | 按 Issue #13 冻结十类两视角、RGB 合成场景和配对门槛，完成工程核查与真实负对照。新增实验资源下载、模型训练与官方异常测试均为零。[执行报告](../reports/TASK-007A-REPORT.md) | 待独立验收。 |

| 2026-12-09 | TASK-007A 独立验收 | 007A 获 ACCEPTED_WITH_CLARIFICATION，决策 STOP_FIXED_LOOP_DYNAMICS。完整 A4 为 20 次 block，单独 K2 和非递归联合各 16 次；旧全候选共享运行 28 次。 研究验收以 COMMENT 记录。[007A 独立验收](https://github.com/xinnan369/anomaly/pull/14#pullrequestreview-6254050392) | ACCEPTED_WITH_CLARIFICATION |
| 2026-12-09 | TASK-007A2 执行交付 | 冻结配置、旧回归、新视角完整矩阵和配对对照已完成。新增实验资源下载、模型训练和官方异常评价均为零。[报告](../reports/TASK-007A2-REPORT.md) | 待独立验收。 |
| 2026-12-09 | TASK-007A2 独立研究验收 | 审查绑定实验提交 `ad5a9bc3ab6a02a353605e40bdce39bbefbd0809`，验收以 GitHub COMMENT 记录。P7 执行 STOP_PATH_P7，Top2 仅保留为开发性线索，P10 保留为普通路径对照。[审查 6256040288](https://github.com/xinnan369/anomaly/pull/16#pullrequestreview-6256040288) | ACCEPTED_WITH_EXCEPTION。PR #16 开放草稿，等待后续任务授权。 |
| 2026-12-09 | TASK-007A2 文档收尾复验 | 文档提交 `b9262f55e2f37a7da1c1038cbdad08bd1a996311` 获 ACCEPTED。研究验收仍是 ACCEPTED_WITH_EXCEPTION，STOP_PATH_P7 维持。GitHub 记录为 COMMENT。[A2 收尾验收](https://github.com/xinnan369/anomaly/pull/16#pullrequestreview-6259879335) | 收尾验收通过，PR #16 开放草稿。 |
| 2026-12-09 | TASK-007A3 P0/P1 交付 | 固定发布及历史使用账本、掩膜身份对照、待授权协议和局限均已登记。独立确认资产未证实。[报告](../reports/TASK-007A3-PRECHECK-REPORT.md) | P0/P1 待独立验收，P2 未获授权。 |
| 2026-12-09 | TASK-007A3 P0/P1 验收 | 固定资产与预登记通过。独立确认及子类映射仍阻塞。实验授权见 Issue #19。[P0/P1 独立验收](https://github.com/xinnan369/anomaly/pull/18#pullrequestreview-6262641862) | ACCEPTED_WITH_CLARIFICATIONS，GitHub COMMENT。 |
| 2026-12-10 | TASK-007A3-P2 交付 | 十类完整矩阵及全部预登记主比较的 10,000 次配对区间已交付。两项主门槛均失败。[执行报告](../reports/TASK-007A3-P2-REPORT.md) | 待独立验收。 |
| 2026-12-10 | TASK-007A3-P2 独立研究验收 | 审查绑定 4ff71195f3c20e09f4a34fc805a7033434e8e04f。ACCEPTED_WITH_EXCEPTION。STOP_P10_TOP2 / STOP_P10_LONG_DELTA。[P2 独立验收](https://github.com/xinnan369/anomaly/pull/20#pullrequestreview-6272175036) | GitHub COMMENT，PR #20 保持开放草稿。 |
| 2026-12-10 | TASK-008B 只读交付 | 光源、采集映射、对齐、缓存与独立资产审计。VICR 仍为待验证研究假设。[TASK-008B 报告](../reports/TASK-008B-FEASIBILITY-REPORT.md) | 待独立验收。 |
| 2026-12-10 | TASK-008B 独立验收 | 只读审计交付通过，VICR 原方案为 REVISE。[008B 独立验收](https://github.com/xinnan369/anomaly/pull/22#pullrequestreview-6273649857) | ACCEPTED_WITH_CLARIFICATIONS，GitHub COMMENT。 |
| 2026-12-10 | TASK-008C 前置交付 | 正常配准未达预登记门槛，停止后续缓存拟合与 H1/H2。[执行报告](../reports/TASK-008C-NRC-MECHANISM-REPORT.md) | BLOCKED_ALIGNMENT，待独立验收。 |
| 2026-12-10 | TASK-008C 独立研究验收 | 审阅提交 1c98d5008d56de5d838d9d68464583d7de2e0e2b，保留 BLOCKED_ALIGNMENT。H1/H2 未执行。[审查 6278567537](https://github.com/xinnan369/anomaly/pull/24#pullrequestreview-6278567537) | ACCEPTED_WITH_CLARIFICATIONS，GitHub COMMENT。 |
| 2026-12-10 | TASK-008C2 交付 | GO_NORMAL_MECHANISM。H3 未执行，历史停止决定维持。[执行报告](../reports/TASK-008C2-ST-NRC-REPORT.md) | 待独立验收。 |
| 2026-12-10 | TASK-008C2 独立研究验收 | 审查绑定 `df28468d746e80dbbb43af26adb749a0b91f82f0`。GO_NORMAL_MECHANISM 仅限正常缓存，H3 未执行，独立确认仍阻塞。[独立研究审查](https://github.com/xinnan369/anomaly/pull/26#pullrequestreview-6279637965) | ACCEPTED_WITH_EXCEPTION，GitHub COMMENT。原报告缺主体。 |
| 2026-12-10 | TASK-008C2 正式报告补交 | 依据原代码、冻结配置、回执、结果及审查记录补齐报告。研究结果与历史停止决定继续有效。[正式报告](../reports/TASK-008C2-ST-NRC-REPORT.md) | 文档待独立验收。 |
| 2026-12-10 | TASK-008C2 文档验收 | 精确绑定 e5e370771c84ee906e6b6afa74b6e4cffdd939ff。[008C2 文档验收](https://github.com/xinnan369/anomaly/pull/26#pullrequestreview-6280345681) | ACCEPTED，GitHub COMMENT。 |
| 2026-12-11 | TASK-008C3 交付 | 研究交付 STOP_FULL_ST_NRC，等待独立验收。保留 BLOCKED_INDEPENDENT_CONFIRMATION，未启动 TASK-008D/E。 [报告](../reports/TASK-008C3-ST-NRC-REAL-DEFECT-REPORT.md) | 待独立验收。 |
| 2026-12-12 | TASK-008C3 | ACCEPTED_WITH_EXCEPTION，维持 STOP_FULL_ST_NRC。T2 仅作实用参照。[研究验收](https://github.com/xinnan369/anomaly/pull/28#pullrequestreview-6309341790)（COMMENT，非 GitHub APPROVE）。 | #28 未合并，精确提交 62dea5333e602513023fa2b9fc93019ffc1f2270。 |
| 2026-12-12 | TASK-009A | TASK-009A · 已见数据定位差距诊断，数学分解指向 B/C，尺度混杂下判为 MIXED，待独立验收。[报告](../reports/TASK-009A-AP-DIAGNOSIS-REPORT.md) | 等待独立验收，未授权后续阶段。 |
| 2026-12-12 | TASK-009A 研究验收 | [009A 研究验收](https://github.com/xinnan369/anomaly/pull/30#pullrequestreview-6309679121) ACCEPTED_WITH_CLARIFICATIONS，MIXED。ABC 数学损失主导，机制归因未定。 | GitHub COMMENT，未合并。 |
| 2026-12-12 | TASK-009B | BLOCKED_C2_REGRESSION。Cube 严格超阈回归不一致，未封存校准阈值，未评价开发集。[报告](../reports/TASK-009B-SCORE-CALIBRATION-REPORT.md) | 待独立审查阻塞证据。 |
| 2026-12-12 | TASK-009B 研究验收 | [009B 验收](https://github.com/xinnan369/anomaly/pull/32#pullrequestreview-6309822644) ACCEPTED_PARTIAL / BLOCKED_C2_REGRESSION，维持 STOP_C6_STRUCTURAL_GATE。六类恒等于 raw，正向最多四类，H1/H2 未实测。 | GitHub COMMENT，未合并。 |
| 2026-12-12 | TASK-009B2 | BASELINE_READY。原生回归与两项正常风险检查通过，待独立验收。[报告](../reports/TASK-009B2-RAW-BASELINE-REPORT.md) | 等待独立验收。 |
| 2026-12-13 | TASK-009B2 研究验收同步 | [009B2 研究验收](https://github.com/xinnan369/anomaly/pull/34#pullrequestreview-6309961659) ACCEPTED_WITH_CLARIFICATIONS / BASELINE_READY。原生回归及两项风险检查通过。 | GitHub COMMENT，未合并。 |
| 2026-12-13 | TASK-010A | STOP_NORMAL_RISK。L4 物件超阈率差的 95% 上界为 +6.67 个百分点，超过 +5 的限额。未进入真实缺陷评价，待独立验收。[报告](../reports/TASK-010A-LOCAL-RESPONSE-REPORT.md) | 等待独立验收。 |
| 2026-12-13 | TASK-010A [研究验收](https://github.com/xinnan369/anomaly/pull/36#pullrequestreview-6319533422) | ACCEPTED_WITH_CLARIFICATIONS。保留 STOP_NORMAL_RISK、STOP_L4_STRUCTURAL_GATE。七类 L4 恒等 L2，最多三类严格正向，E3 NOT_RUN。 | 保留原失败记录。 |
| 2026-12-13 | TASK-010B | MIXED。十类均值块和最大值块粗化分别使宏 Pixel AP 下降 1.3118 和 3.1371 个百分点。前者未达到半 G，二者均有背景混杂。已见数据只读诊断，待独立验收。[报告](../reports/TASK-010B-READOUT-DIAGNOSIS-REPORT.md) | 等待独立验收。 |
| 2026-12-13 | TASK-010B [研究验收](https://github.com/xinnan369/anomaly/pull/38#pullrequestreview-6319707460) | 研究验收 ACCEPTED_WITH_CLARIFICATIONS / MIXED。保留低 FPR 定位护栏。 | GitHub COMMENT，未合并。 |
| 2026-12-13 | TASK-010C | STOP_NORMAL_RISK，E3 NOT_RUN。Mavg 在 Holder 新增两件超阈，物件风险差 95% 上界 +6.67 个百分点，超过 +5 的限额。待独立验收。[报告](../reports/TASK-010C-LAYER-MATCHING-REPORT.md) | 等待独立验收。 |
| 2026-12-14 | TASK-010C [研究验收](https://github.com/xinnan369/anomaly/pull/40#pullrequestreview-6320496915) | ACCEPTED_WITH_CLARIFICATIONS / STOP_NORMAL_RISK，E3 NOT_RUN。 | GitHub COMMENT，未合并。 |
| 2026-12-14 | TASK-011A | RISK_GATE_AUDITED / THRESHOLD_SENSITIVE。三组历史风险区间复现，校准删件敏感范围均跨零。保留原停止决定，待独立验收。[报告](../reports/TASK-011A-RISK-IDENTIFIABILITY-REPORT.md) | 等待独立验收。 |
| 2026-12-15 | TASK-011A [研究验收](https://github.com/xinnan369/anomaly/pull/42#pullrequestreview-6348427290) | ACCEPTED_WITH_CLARIFICATIONS / RISK_GATE_AUDITED / THRESHOLD_SENSITIVE。 | GitHub COMMENT，保留草稿。 |
| 2026-12-15 | TASK-011B | DECOUPLED_BASELINE_READY / GATE_COVERAGE_LIMITED。R0 漏检 94/499 件，十类宏物件召回 81.20%，宏区域覆盖 89.36%。待独立验收。[报告](../reports/TASK-011B-DECOUPLED-ENDPOINTS-REPORT.md) | 等待独立验收。 |
| 2026-12-15 | TASK-011B | [PR #44 复核](https://github.com/xinnan369/anomaly/pull/44#pullrequestreview-6350357194)，保留门控覆盖限制 | ACCEPTED_WITH_CLARIFICATIONS |
| 2026-12-15 | TASK-012A | STOP_CTLE。全样本 Pixel AP 从 6.08013% 到 6.08746%，四项主比较均未达标，三项护栏通过。 [报告](../reports/TASK-012A-CONDITIONAL-TAIL-REPORT.md) | 等待独立验收 |
| 2026-12-16 | TASK-012A | [PR #46 复核](https://github.com/xinnan369/anomaly/pull/46#pullrequestreview-6363281782)，保留 STOP_CTLE | ACCEPTED_WITH_CLARIFICATIONS |
| 2026-12-16 | TASK-012B | STOP_INPUT_INFORMATION_CLAIM/REVISE。已见十类 Pixel AP 为 R0 6.08013%、R1 13.27137%、R2 13.57390%。R2 对 R1 的校正区间跨零，无法确认额外输入细节的贡献。 [报告](../reports/TASK-012B-RESOLUTION-INFORMATION-REPORT.md) | 等待独立验收 |
| 2026-12-17 | TASK-012B | [PR #48 复核](https://github.com/xinnan369/anomaly/pull/48#pullrequestreview-6383104563)，保留 STOP_INPUT_INFORMATION_CLAIM/REVISE | ACCEPTED_WITH_CLARIFICATIONS |
| 2026-12-18 | TASK-013 | STOP_MIISPR_AP。M5 的设计方差低于直接抽样，已见十类 Pixel AP 为 14.10944%，低于同预算 M2 的 15.59786%。 [报告](../reports/TASK-013-MIISPR-REPORT.md) | 等待独立验收 |
| 2026-12-19 | TASK-013 | [PR #51 复核](https://github.com/xinnan369/anomaly/pull/51#pullrequestreview-6411244754)，保留 STOP_MIISPR_AP、013D BLOCKED_EXTERNAL_ASSET、013E NOT_RUN | ACCEPTED_WITH_CLARIFICATIONS |
| 2026-12-19 | TASK-014 | GO_FIXED_AREA_EXPLORATORY。已见十类 P 的 Pixel AP 为 15.76569%，逐件报警面积与 A 恒等。相对简单阈值校准的实用优势未确立。 [报告](../reports/TASK-014-FIXED-AREA-REPORT.md) | 等待独立验收 |
| 2026-12-19 | TASK-014 | [PR #53 项目负责人评论](https://github.com/xinnan369/anomaly/pull/53#pullrequestreview-6420871293)，保留 GO_FIXED_AREA_EXPLORATORY；非正式批准或合并 | ACCEPTED_WITH_CLARIFICATIONS |
| 2026-12-19 | TASK-015 | STOP_BOUNDED_AREA_PRIMARY。C 对 Bcal 的宏召回 +0.66507 个百分点；C 对 P 的 Pixel AP 差 −0.14650，校正下界 −0.23980，未过 −0.20 非劣界。仅为已见集，待独立验收。 [报告](../reports/TASK-015-BOUNDED-AREA-REPORT.md) | 等待独立验收 |
| 2026-12-19 | TASK-015 | [PR #55 验收及 50% 召回勘误](https://github.com/xinnan369/anomaly/pull/55#pullrequestreview-6421715567)，保留 STOP_BOUNDED_AREA_PRIMARY / LIMITED_SINGLE_CATEGORY；未改父版 | ACCEPTED_WITH_CLARIFICATIONS |
| 2026-12-19 | TASK-016 | STOP_LOCAL_RANK。已见十类 J 相对 P 的 Pixel AP 增 +0.30607 个百分点（校正区间 [+0.07857,+0.49388]，8 类提升），未达 +0.50 点差门槛。逐视角面积恒等。 [报告](../reports/TASK-016-PAIRED-LOCAL-CONTRAST-REPORT.md) | 等待独立验收 |
| 2026-12-19 | TASK-016 | [PR #57 项目负责人评论](https://github.com/xinnan369/anomaly/pull/57#pullrequestreview-6422111649)，保留 STOP_LOCAL_RANK 和冻结 P；同一 P 的 50% 切点与各方法独自 50% 的结论分开。非正式批准或合并。 | ACCEPTED_WITH_CLARIFICATIONS |
| 2026-12-19 | TASK-017 | BLOCKED_IMPLEMENTATION。正常开发集 J→R 连通域 1,530→1,236，开发通过；唯一 E3 因阈值键映射错误中止，无测试封印或科学裁决，不补跑。 [报告](../reports/TASK-017-CONNECTED-RECONSTRUCTION-REPORT.md) | 等待验收 |
| 2026-12-19 | TASK-017 恢复 | [首次验收](https://github.com/xinnan369/anomaly/pull/59#pullrequestreview-6422758853)接受 E0–E2。STOP_CONNECTED_AP。首次 BLOCKED_IMPLEMENTATION，获补充授权后第 2 次完成十类 699 件。R 的 Pixel AP 为 16.07755%，相对 P 增加 0.31187 个百分点，低于 +0.50 门槛，保留 P。 预检 c8aa6db，唯一启动 f69a3a7，封印 ce5e781。[报告](../reports/TASK-017-CONNECTED-RECONSTRUCTION-REPORT.md) | ACCEPTED · [验收 #59](https://github.com/xinnan369/anomaly/pull/59#pullrequestreview-6423043807) |
| 2026-12-19 | TASK-018 | E0 六项通过，fit 唯一尝试退出 1。[报告](../reports/TASK-018-CONTEXT-MATCHING-REPORT.md) | BLOCKED_BASELINE_REGRESSION。Bird 首视角同特征回归未通过，已停止，未进入私有测试。保留 P，[首次阻塞归档已接受](https://github.com/xinnan369/anomaly/pull/61#pullrequestreview-6423366562)。 |
| 2026-12-19 | TASK-018 恢复 | [阶段封印](../results/context_matching/recovery/README.md) · 原六项及新增三项通过。 | 首次 BLOCKED_BASELINE_REGRESSION 已归档。授权恢复后 fit、校准通过，开发集 STOP_DEV_FRAGMENTATION（X 1,478 域，P 1,269 域，增加 16.47%）。E3 NOT_RUN。保留 P，待独立验收。 |
| 2026-12-20 | TASK-018 恢复归档复核 | [PR #61 独立复核记录](https://github.com/xinnan369/anomaly/pull/61) · [4b1bd39](https://github.com/xinnan369/anomaly/commit/4b1bd3934df687d4b572c901d9ca4737b1d7765a) | ACCEPTED_WITH_CLARIFICATIONS，仅技术归档。未获 GitHub 正式批准。保留 STOP_DEV_FRAGMENTATION，E3 NOT_RUN。 |
| 2026-12-20 | TASK-018 核心算法补充 | [验证报告](../reports/TASK-018-CORE-VALIDATION.md) · [63 项 CPU 测试与两套环境回执](../results/core_validation/checks.txt) | 已见数据复算与合成检验完成，补充待独立复核。未改变原实验。 |

执行证据见[报告目录](../reports/README.md)。后续记录验收日期、任务 ID、报告与提交链接、验收结论和待修正项。

## 2026-12-20 · TASK-018 / TASK-019

- [#61 最终研究验收](https://github.com/xinnan369/anomaly/pull/61#pullrequestreview-6427546371) 接受恢复及核心补充归档，停止结论不变；+2.19178 点是历史 TASK-014 的 P−A，不是 X 的结果。
- TASK-019 阻塞归档交付，待独立验收；不是 ACCEPTED 或正式批准。
- TASK-019 本机 E0 复核（起点 985f774）完成。[登记回执](../results/complementary_phases/e0.json)为 PASS，[兼容性回执](../results/complementary_phases/e0-local.json)为 BLOCKED_IMPLEMENTATION。原始云端记录不变。未授权后续阶段，[草稿 PR #63](https://github.com/xinnan369/anomaly/pull/63) 待独立验收。
- [#63 前次独立验收](https://github.com/xinnan369/anomaly/pull/63#pullrequestreview-6428737068)接受原 E0 阻塞归档、不放行真实阶段；本次安全及合成整改已交付待验收，不是 TASK-019 验收通过。

- [#63 第二次验收](https://github.com/xinnan369/anomaly/pull/63#pullrequestreview-6428808575)部分通过。按 [#62 补充指令](https://github.com/xinnan369/anomaly/issues/62#issuecomment-7882364642) 修复两处跨表矛盾。28 项检查通过，官方库矩阵 BLOCKED_RESOURCE。本次提交等待独立复核，不授权真实阶段。

- 2026-12-20 · [PR #63](https://github.com/xinnan369/anomaly/pull/63) 官方 E0 八组实跑。[阻塞复核](../results/complementary_phases/e0-official-v3/audit.json)与新回执一致。28 项通过，两个旧审计反例在修订版均被拒绝。官方修订路径仍失败，等待独立验收，未授权真实阶段。

- 2026-12-20 · [第三次验收](https://github.com/xinnan369/anomaly/pull/63#pullrequestreview-6429024444)接受 v3 阻塞归档。新[接口 v4 回执](../results/complementary_phases/e0-interface-v4/receipt.json)仍为 BLOCKED_IMPLEMENTATION，待独立验收。未授权真实阶段。

- 2026-12-20 · [第四次验收](https://github.com/xinnan369/anomaly/pull/63#pullrequestreview-6429973541)接受 v4 诊断与阻塞归档。[v5](../results/complementary_phases/e0-stable-v5/receipt.json) 首次采集因行号绑定错误被拒，勘误后 46 项检查与 CUDA 稳定路径、CPU 对照合成验证通过。等待独立验收，官方兼容性仍阻塞，未授权 E1。

- 2026-12-20 · [第五次验收](https://github.com/xinnan369/anomaly/pull/63#pullrequestreview-6430396517)通过 E0 v5 限定路径。按[补充授权](../instructions/TASK-019-NORMAL.md)完成接入与三段正常回放，[开发回执](../results/complementary_phases/normal-v1/development/seal.json) PASS。本轮待独立验收，E3 NOT_RUN。

## 2026-12-21 · [TASK-019 E3 准备](../instructions/TASK-019-E3.md)

[E1–E2 通过](https://github.com/xinnan369/anomaly/pull/63#pullrequestreview-6430669709)，[ENV 有限例外通过](https://github.com/xinnan369/anomaly/pull/65#pullrequestreview-6430756118)。本次 CPU 准备尚非 E3 验收。

## 2026-12-21 · TASK-019 E3 待独立验收

正常阶段和 ENV 有限例外验收记录沿用。按[专项授权](../instructions/TASK-019-E3.md)执行一次，退出 0。[预登记判定](../results/complementary_phases/e3-v1/summary.json)为 GO_PHASE_EFFICIENCY_EXPLORATORY，未获整体独立验收。原草稿保持打开。

### TASK-020 · #66 · 待独立验收

[第七次验收](https://github.com/xinnan369/anomaly/pull/63#pullrequestreview-6451362801)确认 TASK-019 单次 E3、保留 GO_PHASE_EFFICIENCY_EXPLORATORY 和 P；[ENV 有限例外](https://github.com/xinnan369/anomaly/pull/65#pullrequestreview-6430756118)止于环境工具。#66 独立授权封存小表复算，未消耗新 E3 授权，不是独立确认。[报告](../reports/TASK-020-PAIRING-ATTRIBUTION.md)。


## TASK-023 独立提交，待验收

状态为 PARTIAL / BLOCKED_ASSETS，非负责人验收或合并。65 项测试中 64 通过、1 项真 PyTorch 核验证因环境缺失跳过；历史独立审计核对 68 个源和 19 个产物。无新增真实评价尝试。[证据与局限](../reports/TASK-023-BACKBONES-BASELINES.md)。

## TASK-023 正常冻结补记（2026-12-23）

这是执行侧正常门和封印[自检](../results/backbones_baselines/normal-gate-audit.json)，不是外部独立验收：四项正常阶段 PASS，尚无已见预测或评分，未合并。

## TASK-023 已见隔离阻塞补记（2026-12-23）

这是执行侧对[公开脱敏保管回执](../results/backbones_baselines/seen-rgb-isolation-and-capacity.json)的归档，不是独立验收通过。两次合成前置检查均未进入隔离 Python，0 次真实已见尝试；S 缺陷效果留空。

## TASK-023 终态补记（2026-12-25，等待独立最终验收）

负责人已通过正常阶段、十类预测保管与恢复、独立 §2 评分前修订；全 60 数组再在实际独立受限配置完整验证，原65＋新版25＋独立45＋新版三角色111合成/回归通过。真实独立元数据计划也通过。源物化唯一尝试首个原生文件未满足冻结精确二值集合；0 文件/0 字节物化，stop 回执与空输出独立复核。正式标签准备/评分均 0，未作历史像素或总体量真实比较，ViT-S 无指标。**终态 PARTIAL / BLOCKED_LABEL_AUTHORITY_NATIVE_NONBINARY，非性能验收或合并。** [全证据](../reports/TASK-023-BACKBONES-BASELINES.md)。


## TASK-023 灰度兼容后的单次终态（2026-12-25）

按[独立审查](https://github.com/xinnan369/anomaly/pull/73#issuecomment-8058375155)独立通过原 65、共享 25、旧独立 45（原 v1；新 v2 不声称旧掩膜函数逐字相同）、新灰度 17、三角色 123 以及真实原字节角色校验。正式唯一 labelprep 返回 1，证明文件说明 BLOCKED_MASK_SEMANTICS_MISMATCH；独立同次见证见[最新状态](../results/backbones_baselines/io-recovery-v1/native-gray-v2/latest-terminal-status.json)。真实输出与固定历史三项总体量不符，停止全部新评分，正式score 0/1；不是性能验收。此条为执行交付及独立证据引用，不冒充负责人签名；保持原 PR 草稿，不合并。

## 2026-12-25 · 原 PR #73 的 TASK-023A 独立事后交付（等待项目负责人验收）

新任务保管 1/1、H/N 各 10 类通过；唯一新评分 1/1 已完成，独立数值终检复算全部 120 向量、12 方法宏区间、10 配对对照与两项差中差，未重新评分。[完整报告](../reports/TASK-023A-MASK-SENSITIVITY.md) · [保管/评分准入](../results/task023a_mask_sensitivity/audit/score-admission.json) · [数值独立终检](../results/task023a_mask_sensitivity/audit/independent-final-numeric.json)。原 #71 仍为 PARTIAL / BLOCKED_MASK_SEMANTICS_MISMATCH，正式 score 0/1；本次独立事后评分 1/1，保留 P。 保持原 PR 草稿，不代表项目负责人签字，不自动合并。
