# 执行报告

**2026-12-21 · [TASK-019 E3 单次评价](TASK-019-COMPLEMENTARY-PHASES-REPORT.md)**　GO_PHASE_EFFICIENCY_EXPLORATORY。C20 宏 Pixel AP 15.92735%，同预算相对 B +0.32948 个百分点，8/10 类提高。仅已见数据探索，保留 P，等待独立验收。

任务报告按 `TASK-<编号>-REPORT.md` 命名。报告记录任务范围、结果、证据与阻塞，并注明实际使用的命令、环境、参数和随机种子。不适用的字段注明原因。

| 任务 | 报告路径 | 状态 |
| --- | --- | --- |
| [TASK-001](../instructions/TASK-001.md) | [M²AD-Synergy 数据集与实验协议审计](TASK-001-REPORT.md) · [整改复跑日志](evidence/TASK-001/test-log.txt) | ACCEPTED |
| TASK-002 | [执行报告](TASK-002-REPORT.md) · [基线结果](../results/baselines/README.md) | ACCEPTED_WITH_EXCEPTION / 有限例外验收通过。[已合并 PR #2](https://github.com/xinnan369/anomaly/pull/2) |
| TASK-003 | [执行报告](TASK-003-REPORT.md) · [结果与证据](../results/vicad_syn/README.md) | ACCEPTED。完整原型和真实负结果。 |
| [TASK-004](../instructions/TASK-004.md) | [执行报告](TASK-004-REPORT.md) · [下载事实审计](TASK-004-DOWNLOAD-AUDIT.md) · [结果索引](../results/vicad_refinement/README.md) | ACCEPTED_WITH_DOCUMENTED_HISTORICAL_EXCEPTION |
| [TASK-005](../instructions/TASK-005.md) | [执行报告](TASK-005-REPORT.md) · [结果索引](../results/comprehensive_evaluation/README.md) | 研究验收 ACCEPTED_WITH_EXCEPTION，独占时延未测。GitHub 正式审批和合并待完成。[有限例外验收](https://github.com/xinnan369/anomaly/pull/6#pullrequestreview-6102320741) |
| [TASK-006A](../instructions/TASK-006A.md) | [执行报告](TASK-006A-REPORT.md) · [结果索引](../results/mechanism_audit/README.md) | 研究交付 ACCEPTED_WITH_EXCEPTION，E1/E5 受子类映射阻塞，E6 部分完成。 |
| [TASK-006B-LRI](../instructions/TASK-006B-LRI.md) | [执行报告](TASK-006B-LRI-REPORT.md) · [结果索引](../results/lri_mechanism/README.md) | 研究交付 ACCEPTED，STOP_FULL_COVARIANCE。 |
| [TASK-007A](../instructions/TASK-007A.md) | [执行报告](TASK-007A-REPORT.md) · [结果与图表](../results/looped_backbone/README.md) | 研究验收 ACCEPTED_WITH_CLARIFICATION，STOP_FIXED_LOOP_DYNAMICS。 |
| [TASK-007A2](../instructions/TASK-007A2.md) | [执行报告](TASK-007A2-REPORT.md) · [结果索引](../results/path_fusion/README.md) | ACCEPTED_WITH_EXCEPTION。停止 P7 核心主张，保留 Top2 开发性线索。[独立验收](https://github.com/xinnan369/anomaly/pull/16#pullrequestreview-6256040288) |
| [TASK-007A3](../instructions/TASK-007A3.md) | [P0/P1 预查报告](TASK-007A3-PRECHECK-REPORT.md) · [证据索引](../results/generalization_audit/README.md) | P0/P1 已获 ACCEPTED_WITH_CLARIFICATIONS，独立确认 BLOCKED_INDEPENDENT_CONFIRMATION。[P0/P1 独立验收](https://github.com/xinnan369/anomaly/pull/18#pullrequestreview-6262641862) |
| [TASK-007A3-P2](../instructions/TASK-007A3-P2.md) | [单次探索评价](TASK-007A3-P2-REPORT.md) · [证据索引](../results/real_defect_evaluation/README.md) | ACCEPTED_WITH_EXCEPTION。STOP_P10_TOP2 / STOP_P10_LONG_DELTA。[P2 独立验收](https://github.com/xinnan369/anomaly/pull/20#pullrequestreview-6272175036) |
| [TASK-008B](../instructions/TASK-008B.md) | [VICR 可行性审计](TASK-008B-FEASIBILITY-REPORT.md) · [证据索引](../results/vicr_audit/README.md) | ACCEPTED_WITH_CLARIFICATIONS，REVISE。独立确认阻塞。[008B 独立验收](https://github.com/xinnan369/anomaly/pull/22#pullrequestreview-6273649857) |
| [TASK-008C](../instructions/TASK-008C.md) | [NRC-AD 正常前置审计](TASK-008C-NRC-MECHANISM-REPORT.md) · [证据](../results/nrc_mechanism/README.md) | BLOCKED_ALIGNMENT，交付已获 ACCEPTED_WITH_CLARIFICATIONS，H1/H2 未执行。[独立验收](https://github.com/xinnan369/anomaly/pull/24#pullrequestreview-6278567537) |
| [TASK-008C2](../instructions/TASK-008C2.md) | [ST-NRC 正常机制](TASK-008C2-ST-NRC-REPORT.md) · [证据](../results/st_nrc_mechanism/README.md) | 研究交付 ACCEPTED_WITH_EXCEPTION，GO_NORMAL_MECHANISM。正式报告已验收。[独立研究审查](https://github.com/xinnan369/anomaly/pull/26#pullrequestreview-6279637965) |
| [TASK-008C3](../instructions/TASK-008C3.md) | [执行报告](TASK-008C3-ST-NRC-REAL-DEFECT-REPORT.md) | ACCEPTED_WITH_EXCEPTION，维持 STOP_FULL_ST_NRC。T2 仅作实用参照。[研究验收](https://github.com/xinnan369/anomaly/pull/28#pullrequestreview-6309341790)（COMMENT，非 GitHub APPROVE）。 |
| [TASK-009A](../instructions/TASK-009A.md) | [报告](TASK-009A-AP-DIAGNOSIS-REPORT.md) | TASK-009A · [009A 研究验收](https://github.com/xinnan369/anomaly/pull/30#pullrequestreview-6309679121) ACCEPTED_WITH_CLARIFICATIONS，MIXED。ABC 数学损失主导，机制归因未定。 |
| [TASK-009B](../instructions/TASK-009B.md) | [报告](TASK-009B-SCORE-CALIBRATION-REPORT.md) | [009B 验收](https://github.com/xinnan369/anomaly/pull/32#pullrequestreview-6309822644) ACCEPTED_PARTIAL / BLOCKED_C2_REGRESSION，维持 STOP_C6_STRUCTURAL_GATE。六类恒等于 raw，正向最多四类，H1/H2 未实测。 |
| [TASK-009B2](../instructions/TASK-009B2.md) | [报告](TASK-009B2-RAW-BASELINE-REPORT.md) | [009B2 研究验收](https://github.com/xinnan369/anomaly/pull/34#pullrequestreview-6309961659) ACCEPTED_WITH_CLARIFICATIONS / BASELINE_READY。原生回归及两项风险检查通过。 |
| [TASK-010A](../instructions/TASK-010A.md) | [报告](TASK-010A-LOCAL-RESPONSE-REPORT.md) | STOP_NORMAL_RISK。L4 物件超阈率差的 95% 上界为 +6.67 个百分点，超过 +5 的限额。ACCEPTED_WITH_CLARIFICATIONS。同时保留 STOP_L4_STRUCTURAL_GATE。七类 L4 恒等 L2，最多三类严格正向，E3 NOT_RUN。 |
| [TASK-010B](../instructions/TASK-010B.md) | [报告](TASK-010B-READOUT-DIAGNOSIS-REPORT.md) | MIXED。十类均值块和最大值块粗化分别使宏 Pixel AP 下降 1.3118 和 3.1371 个百分点。前者未达到预设的 1.4232 点门槛，二者均有背景混杂。研究验收 ACCEPTED_WITH_CLARIFICATIONS / MIXED。 |
| [TASK-010C](../instructions/TASK-010C.md) | [报告](TASK-010C-LAYER-MATCHING-REPORT.md) | STOP_NORMAL_RISK，E3 NOT_RUN。Mavg 在 Holder 新增两件超阈，物件风险差 95% 上界 +6.67 个百分点，超过 +5 的限额。研究验收 ACCEPTED_WITH_CLARIFICATIONS。 |
| [TASK-011A](../instructions/TASK-011A.md) | [报告](TASK-011A-RISK-IDENTIFIABILITY-REPORT.md) | RISK_GATE_AUDITED / THRESHOLD_SENSITIVE。三组历史风险区间复现，校准删件敏感范围均跨零。保留原停止决定，研究验收 ACCEPTED_WITH_CLARIFICATIONS。 |
| [TASK-011B](../instructions/TASK-011B.md) | [报告](TASK-011B-DECOUPLED-ENDPOINTS-REPORT.md) | DECOUPLED_BASELINE_READY / GATE_COVERAGE_LIMITED。R0 漏检 94/499 件，十类宏物件召回 81.20%，宏区域覆盖 89.36%。[ACCEPTED_WITH_CLARIFICATIONS](https://github.com/xinnan369/anomaly/pull/44#pullrequestreview-6350357194)。 |
| [TASK-012A](../instructions/TASK-012A.md) | [报告](TASK-012A-CONDITIONAL-TAIL-REPORT.md) | STOP_CTLE。全样本 Pixel AP 从 6.08013% 到 6.08746%，四项主比较均未达标，三项护栏通过。 [ACCEPTED_WITH_CLARIFICATIONS](https://github.com/xinnan369/anomaly/pull/46#pullrequestreview-6363281782)。 |
| [TASK-012B](../instructions/TASK-012B.md) | [报告](TASK-012B-RESOLUTION-INFORMATION-REPORT.md) | STOP_INPUT_INFORMATION_CLAIM/REVISE。已见十类 Pixel AP 为 R0 6.08013%、R1 13.27137%、R2 13.57390%。R2 对 R1 的校正区间跨零，无法确认额外输入细节的贡献。 [ACCEPTED_WITH_CLARIFICATIONS](https://github.com/xinnan369/anomaly/pull/48#pullrequestreview-6383104563)。 |
| [TASK-013](../instructions/TASK-013.md) | [报告](TASK-013-MIISPR-REPORT.md) | STOP_MIISPR_AP。M5 的设计方差低于直接抽样，已见十类 Pixel AP 为 14.10944%，低于同预算 M2 的 15.59786%。 [ACCEPTED_WITH_CLARIFICATIONS](https://github.com/xinnan369/anomaly/pull/51#pullrequestreview-6411244754)。 |
| [TASK-014](../instructions/TASK-014.md) | [报告](TASK-014-FIXED-AREA-REPORT.md) | GO_FIXED_AREA_EXPLORATORY。已见十类 P 的 Pixel AP 为 15.76569%，逐件报警面积与 A 恒等。相对简单阈值校准的实用优势未确立。 [ACCEPTED_WITH_CLARIFICATIONS](https://github.com/xinnan369/anomaly/pull/53#pullrequestreview-6420871293)。 |
| [TASK-015](../instructions/TASK-015.md) | [报告](TASK-015-BOUNDED-AREA-REPORT.md) · [结果索引](../results/bounded_area/README.md) | STOP_BOUNDED_AREA_PRIMARY。C 对 Bcal 的宏召回 +0.66507 个百分点；C 对 P 的 Pixel AP 差 −0.14650，校正下界 −0.23980，未过 −0.20 非劣界。仅为已见集，[ACCEPTED_WITH_CLARIFICATIONS / STOP_BOUNDED_AREA_PRIMARY](https://github.com/xinnan369/anomaly/pull/55#pullrequestreview-6421715567)。 |
| [TASK-016](../instructions/TASK-016.md) | [报告](TASK-016-PAIRED-LOCAL-CONTRAST-REPORT.md) · [结果索引](../results/paired_local_contrast/README.md) | STOP_LOCAL_RANK。已见十类 J 相对 P 的 Pixel AP 增 +0.30607 个百分点（校正区间 [+0.07857,+0.49388]，8 类提升），未达 +0.50 点差门槛。逐视角面积恒等。 待独立验收。 |
| [TASK-017](../instructions/TASK-017.md) | [报告](TASK-017-CONNECTED-RECONSTRUCTION-REPORT.md) · [结果索引](../results/connected_reconstruction/README.md) | STOP_CONNECTED_AP。首次 BLOCKED_IMPLEMENTATION，获补充授权后第 2 次完成十类 699 件。R 的 Pixel AP 为 16.07755%，相对 P 增加 0.31187 个百分点，低于 +0.50 门槛，保留 P。ACCEPTED · [验收 #59](https://github.com/xinnan369/anomaly/pull/59#pullrequestreview-6423043807)。 |
| [TASK-018](../instructions/TASK-018.md) | [报告](TASK-018-CONTEXT-MATCHING-REPORT.md) · [核心算法验证](TASK-018-CORE-VALIDATION.md) · [首次证据](../results/context_matching/README.md) · [恢复证据](../results/context_matching/recovery/README.md) | 首次 BLOCKED_BASELINE_REGRESSION 已归档。授权恢复后 fit、校准通过，开发集 STOP_DEV_FRAGMENTATION（X 1,478 域，P 1,269 域，增加 16.47%）。E3 NOT_RUN。保留 P。恢复技术归档获 ACCEPTED_WITH_CLARIFICATIONS，核心算法补充待复核。 |

## 初始化执行记录

- 日期为 2026-11-19（北京时间）。本次工作建立 9 份项目 Markdown 文档，定义协作规则、研究计划和 TASK-001 交付要求。TASK-001 保持待授权。
- 环境为 Windows、PowerShell 7.6.9、Git 2.53.0.windows.2、GitHub CLI 2.95.0 与 Python 3.13.2。随机种子和实验参数不适用。
- `Get-ChildItem -Force` 仅列出 `.git`，`git status --short --branch` 报告本地 `master` 尚无提交，`git remote -v` 无输出。
- `gh api repos/xinnan369/anomaly --jq '{default_branch,size,permissions}'` 返回默认分支为 `main`、仓库大小为 0。对远端执行 `git ls-remote --symref` 查询 `HEAD` 和 `refs/heads/*` 时未返回任何引用。
- 自检核对了 9 份 Markdown 文件、相对链接及标题锚点、12 条协作规则、12 项审计要求和 10 个报告章节。`git diff --check` 和 `git diff --cached --check` 均通过。

## TASK-019

[本机 E0 报告](TASK-019-COMPLEMENTARY-PHASES-REPORT.md) · [登记回执](../results/complementary_phases/e0.json) · [兼容性回执](../results/complementary_phases/e0-local.json) · [结果索引](../results/complementary_phases/README.md)。登记入口 PASS，ADEval 补充检查 BLOCKED_IMPLEMENTATION。无真实阶段结果。

[第一轮 E0 整改](TASK-019-COMPLEMENTARY-PHASES-REPORT.md#e0-整改及合成复验2026-12-20) · [版本回执](../results/complementary_phases/e0-revision/receipt.json)：24/24 合成检查通过，官方库复验仍阻塞，真实阶段 NOT_RUN。

[第二轮 E0 整改](TASK-019-COMPLEMENTARY-PHASES-REPORT.md) · [回执](../results/complementary_phases/e0-audit/receipt.json) · [检查明细](../results/complementary_phases/e0-audit/validation.json)。合成检查 28/28，官方库未运行，维持 BLOCKED_RESOURCE。

[E0 官方八组实跑](TASK-019-COMPLEMENTARY-PHASES-REPORT.md) · [本轮回执](../results/complementary_phases/e0-official-v3/receipt.json) · [独立复算](../results/complementary_phases/e0-official-v3/audit.json)。28/28 回归通过，original 2/8、revision 0/8 通过，BLOCKED_IMPLEMENTATION，待独立验收。

[E0 接口 v4 报告](TASK-019-COMPLEMENTARY-PHASES-REPORT.md) · [合成矩阵](../results/complementary_phases/e0-interface-v4/metrics.json) · [复核](../results/complementary_phases/e0-interface-v4/audit.json)。33/33 项通过，官方修订路径 4/8 通过，BLOCKED_IMPLEMENTATION。

[E0 v5 稳定积分](TASK-019-COMPLEMENTARY-PHASES-REPORT.md) · [逐次证据](../results/complementary_phases/e0-stable-v5/calls.json) · [复核](../results/complementary_phases/e0-stable-v5/audit.json)。CUDA 稳定路径合成验证通过，CPU 对照通过，官方兼容性仍阻塞。

[TASK-019 E1–E2](TASK-019-COMPLEMENTARY-PHASES-REPORT.md) · [配对风险](../results/complementary_phases/normal-v1/development/risk.json)。TASK-019 正常开发护栏 PASS，等待独立验收。P 精确回归，C20 仅通过正常风险检查。保留 P，E3 未授权且 NOT_RUN。

- [TASK-020 · 配对采样与误报来源机制研究](TASK-020-PAIRING-ATTRIBUTION.md)


## TASK-022 · Eyecandies 六光照迁移

六观测处理、逐类缺失项、编码预算与审批清单已归档；两个 AP 主对照未检验，不作非劣或真实工业外推。 [独立报告](TASK-022-EYECANDIES.md)。

续查：[十包 CPU 准备](TASK-022-CPU-PREPARATION.md) · [冻结程序本机 CUDA 联调](TASK-022-LOCAL-CUDA-PREFLIGHT.md)。合成通过不构成六光照定位结果。

[TASK-022：十类正常预备研究、独立复算与正式公测缺项](TASK-022-PREPARATORY-NORMAL-RESULTS.md)。

[TASK-022：正式ADEval边界及正常工件交接静态审计](TASK-022-FORMAL-BOUNDARY-HANDOFF-AUDIT.md)。

[TASK-022 负责人正式继续授权](../instructions/TASK-022-FORMAL-AUTHORIZATION.md)及[预公开修订证据](../results/eyecandies_transfer/formal-run/pre-public-preparation.json)。

[TASK-022 正式正常冻结公测前回执](TASK-022-FORMAL-NORMAL-FREEZE.md)。

[TASK-022 Eyecandies 正式公开一次评价报告](TASK-022-FORMAL-EYECANDIES-RESULTS.md)。


## TASK-022 · 2026-12-25 同一固定快照事后补评（原冻结结果仍 PARTIAL）
原 [#70](https://github.com/xinnan369/anomaly/issues/70) 与原 [PR #72](https://github.com/xinnan369/anomaly/pull/72)：已接受原 500 件预测与七类评分/失败留证；经负责人委托的[独立验收及限定补评](https://github.com/xinnan369/anomaly/pull/72#issuecomment-8057987970)，仅 CPU 补评原缺失三类，原预测、七类分数和配对 draws 原字节保留。事后同一已见快照 10/10 类、500 件（260 正常/240 异常）；原数值判据 C12−B12 +0.30179 pp，97.5% 校正区间 [0.05413, 0.57382]、7/10 正向，C12−B24 −0.04134 pp，校正区间 [−0.16076, 0.06752]，两项事后数值门 PASS。原正式预登记实验仍为 PARTIAL，保留 P；非新盲测、非实测加速，也不证明最优配对优于随机平衡。已单独提交 [事后补评报告](TASK-022-POSTHOC-SNAPSHOT-RESULTS.md)；独立验收已复核数值，原 draft PR 不合并。
