# 研究决策

## 2026-11-19 项目启动顺序

先建立文档体系，再由明确指令启动数据集与实验协议审计。M²AD-Synergy 为拟研究协议，Car、Cube、Doll、Ring 为待核实的候选类别。DINOv2 ViT-B/14 为基础模型候选，项目章程中的四项方法均处于待验证状态。当前没有已验证的算法决策。

后续每项重要算法变更应记录日期、任务 ID、变更内容、理由、证据、对评估协议的影响及对应报告或提交。证据不足的结论标注为待验证。

## 2026-11-19 · TASK-002 第一阶段环境和基线

- 选用 WSL2 Ubuntu 22.04 和独立的 Python 3.11.11 环境，优先验证本机 RTX 3090。选用已有 CUDA 12.1 可运行记录的 PyTorch 2.2.2，保留上游 README 的 Python 3.9 / PyTorch 2.1.2 组合为尚未复测的参考环境。
- 优先检查 Dinomaly，因为它与研究候选共享 DINOv2 ViT-B/14 骨干，官方配置指定有四个 register token 的版本。INP-Former 使用同一注册版骨干，先核对配置和依赖入口。
- 固定 TASK-001 已审计的官方提交和发布清单。Car 试运行用两个互不重叠的官方训练正常实例，保持官方预处理、模型、损失、优化器和单图打分。阶段一只验证一次更新和留出图推理，正式 Synergy 数据划分、融合定义和评估留待独立验收。

[环境锁及复跑命令](../tools/environment/README.md) · [TASK-002 报告](../reports/TASK-002-REPORT.md)

## 2026-11-19 · TASK-002 第二阶段复现协议

- WSL2 上新建 Python 3.11.11 venv，按现有 87 项锁文件安装。与实装版本逐项比对通过，沿用原锁文件。实测设备为 RTX 3090，RTX 4090 兼容性仍待实测。
- 固定上游 `a606aa0e1614f23dad70da26430dd66095192141`、发布 `05abc5d03167354a7ef98541236b5c0bd00abadf` 与 Meta 的 DINOv2 ViT-B/14 reg4 权重。按 Car、Cube、Doll、Ring 顺序先执行 Dinomaly 再执行 INP-Former，每组要求该类完整档案通过 SHA-256、路径及 CRC 检查。数据划分沿用官方清单。
- 正式入口使用官方 100 epoch、batch 12、预处理、模型、损失、优化器、打分及 Synergy 评估。外部启动器将第 50 和第 100 epoch 的内联测试替换为上游已有的空评估。各组从第 100 epoch 的冻结检查点运行独立的官方评价，先验证 Car/Dinomaly，再顺序执行其余七组。外部启动器关闭逐图渲染并保留原始数组，公式和评估样本集合按官方实现执行。
- 子组诊断用固定版本的 `Evaluator` 在最终推理输出上计算。逐视角和光照报告标明各自输入及无定义的组，方法比较等待完整数据，测试集结果不得用于选择参数或检查点。

[环境和命令](../tools/environment/README.md#第二阶段完整基线) · [第二阶段记录](../reports/TASK-002-REPORT.md#第二阶段执行记录)

## 2026-11-19 · TASK-002 实例身份与闭环顺序整改

- 以官方的物件身份 `(object_name, cls_name, object_anomaly)` 和视角身份 `(object_name, cls_name, view, object_anomaly)` 重建期望组。官方输出不带完整身份且顺序由集合遍历决定，因此在相同显示类名与名称下对分数、标签、热图和掩膜一对一匹配，保留重复条目。
- O-AUROC 使用物件标签。I-AUROC 和原图诊断的样本真值取评价尺寸下的掩膜存在性，AUPRO 使用掩膜连通区域。输出保留图像级元数据标签与掩膜真值的计数和分歧，只有单一掩膜标签的子组记空值。
- 先完整训练并评价 Car/Dinomaly 验证工程流程，后续配置仍由固定上游确定。最终检查点需匹配固定源码、配置 SHA-256、模型、类别、发布版、权重哈希、100 epoch 和 30,000 次迭代，且须由训练完成记录绑定其路径和 SHA-256。

[审查](https://github.com/xinnan369/anomaly/pull/2#pullrequestreview-5974527521) · [整改证据](../reports/TASK-002-REPORT.md#第二阶段审查整改与正式实验)

## 2026-11-22 · TASK-002 基线交付与检查点恢复

- Dinomaly/Doll 的原训练在第 11,241 步因非有限损失停止。正式结果使用第 37 epoch、第 11,100 步的检查点恢复，保持官方模型、学习率计划、批量和精度。检查点可以恢复权重、Adam 与调度器，缺少 RNG 和数据加载器状态，必须标明续跑。恢复后的前 300 步通过输入、输出、梯度和优化器有限值检查。
- 四类实测保留各类别和四类宏平均。按视角、光照及其组合报告诊断；正常件高分倾向使用逐光照 P95 描述。测试结果仅用于报告和形成后续待验证假设。跨光照预测与可靠性加权均保留为待验证方向，暂无能区分二者贡献的对照结果。

[正式结果和诊断](../reports/TASK-002-REPORT.md#第二阶段最终结果) · [Doll 恢复凭据](../results/baselines/evidence/doll-recovery.json)

## 2026-11-22 · TASK-002 连续训练与冻结复评

- 依据审查，为 Dinomaly/Doll 单独启动一轮官方 seed 42 连续训练。恢复版标记为 RECOVERED_DEVIATION，仅用于工程历史和差异说明。正式结果依预先固定的检查点来源确定。
- 使用只读观察器检查张量数值，保留实际批次与 RNG 状态。官方模型、数据变换、损失、优化器、调度和评价流程沿用固定版本。再次发生异常时保留现场，任何配置偏离须另行记录。
- 观测到官方 LinearAttention2 的一个归一化分母为零并产生非有限倒数。分母稳定化将改变官方计算，须另行授权和标注偏差。当前不采用恢复版替换失败行。[诊断证据](../results/baselines/evidence/doll-forensic-replay.json)
- 7/8 组连续训练和冻结评价有通过记录，最终整改存在阻塞。物件判别、融合视角判别与像素定位分别比较。后续跨光照预测与可靠性加权仍是待验证假设，测试指标不参与超参数选择。

[审查](https://github.com/xinnan369/anomaly/pull/2#pullrequestreview-6009448364) · [执行报告](../reports/TASK-002-REPORT.md#第二阶段最终结果)

## 2026-11-23 · TASK-002 分母保护和官方复现边界

- 有界回放验证有限 q/k 在 FP32 舍入后出现精确为零的分母。采用 FP64 稳定公式重算可保留正分母。
- 训练前固定下界 1e-6。运行时只调整分母的倒数。Dinomaly-stabilized 使用独立 NUMERICALLY_STABILIZED 身份。测试数据用于冻结权重的评价。
- 七组原版已复核，原版 Dinomaly/Doll 保留故障结论，稳定版完成冻结评价及复评。七组原版保持 OFFICIAL_CLEAN，故障行 OFFICIAL_FAILED，续跑历史 RECOVERED_DEVIATION。整体对比保留缺失项。
- 建议对 TASK-002 作有限例外结项。七组原版和 Doll 的可复现原版故障给出清楚的证据边界，稳定版另外验证了在相同固定配置下，预先固定的分母下界可以支撑完整训练与评价。该建议待独立验收。

[审查记录](https://github.com/xinnan369/anomaly/pull/2#pullrequestreview-6011031984) · [数值与复验报告](../reports/TASK-002-REPORT.md#第二阶段最终结果)

## 2026-11-23 · TASK-003 固定设计与证据范围

- TASK-002 以有限例外验收结果作为参考。完整连续训练轨迹、原版失败、稳定性变体与历史恢复分别保留。[TASK-002 结果](../results/baselines/README.md)
- 主干保持冻结。预测严格使用同视角的九个源光照。上下文扰动与独立头参数变化形成不同信号，二者都采用实际测量。
- A1–A4 复用冻结输出。等权走官方原样融合。加权只影响同视角的光照分数与热图。配置在首个正式测试指标前固定。扩展优先级为 Cube、Doll、Ring 的 A2/A3。
- 与原版 INP-Former 对照时，O-AUROC 高于 0/4 类、I-AUROC 高于 0/4 类、AUPRO 高于 0/4 类。与有有效指标的原版 Dinomaly 对照时，O-AUROC 高于 0/3 类、I-AUROC 高于 0/3 类、AUPRO 高于 0/3 类。联合可靠性相对等权时，O-AUROC 上升 3/4 类、I-AUROC 上升 2/4 类、AUPRO 上升 0/4 类。分项结果支持评估局部收益，当前一次固定种子实验不足以确认一致提升。个别诊断只作为后续研究假设。详细代价和局限见报告。

[数学定义和执行结果](../reports/TASK-003-REPORT.md) · [条件统计](../results/vicad_syn/metrics/condition-profiles.csv)


## 2026-11-23 · TASK-004 正常数据选型与独立确认

- 已见四类上的 v1 复查用于探索。保留原版全部指标。用异常掩膜几何、原始 patch 残差、两类不确定性与配对融合诊断检验机制。跨光照污染的因果证据来自正常图像上的受控扰动。
- 比较第 4、8、12 块的冻结 DINOv2 patch 特征，第 12 块保留原版留一光照预测器。中间层用九参考光照的归一化平均。参照原型使用正常训练对象，在视角、光照、层和 patch 内单独拟合。原型提供对待测参考污染不敏感的路径。
- 同一预测输出比较等权、原版整图权重、局部双信号、稳定性单信号、认知单信号和混入 25% 等权的保护方案。保护为非负残差提供逐 patch 的最低等权份额。
- 阈值、模型、融合选择和报告种子均来自预登记及正常数据。确认类别顺序为 Bird、Motor、Teapot、Tube、Dice、Holder。第 12 epoch 为固定权重。已见四类上的后续正式指标归为 exploratory。
- 已验收的实验及基线身份在对照中依旧分别记录。原版 Dinomaly/Doll 失败，稳定化变体与历史恢复是独立身份。不同出处的已发表指标及本地复现注明来源与发布差异。

[任务与预登记](../instructions/TASK-004.md) · [执行报告](../reports/TASK-004-REPORT.md)

正常代理固定选择 D_combined / patch_stability。65.02% 的宏平均像素 AP 用于开发选型。冻结 SHA 为 `91ec34558507cb6d9a23aeed6dc51ca51d21e50a`。已见类别 4/4，独立确认 6/6。根据独立确认结果评估方法贡献。 [冻结证据](../results/vicad_refinement/evidence/freeze.json)

## 2026-11-24 · TASK-004 审查后的证据与传输决策

- 维持预登记方案、24 项正常代理候选及冻结的 D_combined / patch_stability。复评读取已存融合数组。正式确认是同一检查点的组合改动，不能独立归因给多层特征、正常原型或 patch 级融合。三个组件的拆分证据仍来自正常代理实验。
- 六类以类别等权计算每种子宏平均，报告跨 42、43、44 的样本标准差。作者表格与本机实验分列。评估结论限于 M²AD 当前固定发布，论文定位为机制研究。计划中的同环境基线留待进一步授权。
- 网络获取集中到签名审批入口，记录单文件及任务累计预算、分块和绑定端点。旧的境外 CDN 记录作历史证据保留。本轮零下载、零正式训练。[科研核验](../results/vicad_refinement/evidence/formal-audit.json) · [下载事实审计](../reports/TASK-004-DOWNLOAD-AUDIT.md)

## 2026-11-24 · TASK-005 公平比较与重采样

- B0 和 B6 使用 TASK-004 的同一 seed 及检查点。B1、B2 使用相同正常原型，B2 与 B3 区分正常参考和跨光照预测，B4 与 B6 区分评分本身和局部稳定性融合。现有十类已经见过测试标签，本轮比较归入补充和探索性证据。
- 正式对照矩阵、种子与物件级配对 bootstrap 在正式读取新结果前冻结。登记提交 `48aa0ce066deb050f3da6ee33775a1640a1e2fd8`，配置 SHA-256 `66d864ae2e06b6ee0429253ebdb7ea06acc9918ec3827dc0a24a513e3522ff1e`。以类别、实例编号和正常／异常身份对齐，各物件的全部视角一并重采样。AUPRO 在能逐次复验官方算法之前留空区间。
- 物件数按本地固定发布。Dice 每轮 290 个训练 batch，Holder 有 690 个测试 batch。两类均维持官方 100 epoch。原版失败与数值稳定变体继续分列。仅使用本地缓存，新增下载预算为零。[任务预登记](../instructions/TASK-005.md)

## 2026-11-29 · TASK-005 实证范围

- 十类 seed 42 比较支持多层正常原型和预测残差的定位互补性。局部稳定性融合相对等权联合评分的宏平均增益较小，I-AUROC 下降，按逐类消融证据呈现。
- 同环境原版基线以共同覆盖范围比较。Dinomaly/Doll 保持 OFFICIAL_FAILED，稳定版独立分列。已完成的 seed 43、44 扩展保留，当前论文讨论和组件分析使用 seed 42。
- 首次 Bird/Dinomaly 中断与独立连续复验分列。共享负载的耗时作为资源探针。独占条件未取得，GPU 引擎采样单独存档。Dinomaly 的构建期梯度标志和优化器注册数均包含编码器，最终动量状态与模型导出表明实际被优化的是非编码器的 61,425,408 个参数。对比采用实际动量状态、独立列出的骨干及任务权重成本。[执行报告](../reports/TASK-005-REPORT.md)

## 2026-12-08 · TASK-005 收尾

有限例外验收接受未执行独占 GPU 时延测试。共享负载时延仅保留为资源探针，速度比较缺少独占条件证据。后续机制研究在 Issue #8 预登记，等待本 PR 正式审批、合并及任务状态同步。[有限例外验收](https://github.com/xinnan369/anomaly/pull/6#pullrequestreview-6102320741) · [Issue #8](https://github.com/xinnan369/anomaly/issues/8)

## 2026-12-08 · TASK-006A 证据边界

- 物件级划分、原图对比度、条件错配和历史基线复核按冻结方案。固定 E3 物件样本，光度差作为可观测性代理。
- 子类来源缺失时暂停迁移与 zero-shot 推断。按原版 Dinomaly 的实际覆盖比较，Doll 原版故障保持可追溯。后续方法阶段等待负责人据本轮证据决策。[报告](../reports/TASK-006A-REPORT.md)

## 2026-12-08 · TASK-006B-LRI 联合残差证伪

- 006A 的独立验收确认，稀疏光照衰减在缺陷为 7/80、正常伪 ROI 为 14/80，配对描述性区间跨零。结合正常条件标准化不稳定的结果，先做有方向联合统计的最小证伪。[验收记录](https://github.com/xinnan369/anomaly/pull/10#pullrequestreview-6239994473)
- 固定共同中心、trace 尺度和收缩，用正常物件隔离及匹配合成 ROI 对照完整、对角、单位及简单融合。Block 8 完整协方差对角对照仅 +0.077 个百分点，联合对照为 −0.126 个百分点。三层均未通过门槛，停止将完整协方差作为核心创新。[冻结协议](../instructions/TASK-006B-LRI.md) · [报告](../reports/TASK-006B-LRI-REPORT.md)

## 2026-12-08 · TASK-007A 冻结循环证伪

沿用 TASK-006B-LRI 的 STOP_FULL_COVARIANCE 决策，采用固定 DINOv2 5–8 block、K=2/0.5 和正常物件隔离。用普通层间方向变化、无动态、原始外观和同调用量非递归分支拆分贡献。[协议](../instructions/TASK-007A.md)

固定循环路径未达到预登记研发门槛，停止将当前轨迹作为核心创新。 当前结果属于正常物件与合成干预机制证据。保留静态原型锚点及层间对照。后续阶段采用负责人独立授权。[主配对差值](../results/looped_backbone/paired.csv) · [执行报告](../reports/TASK-007A-REPORT.md)

## 2026-12-09 · TASK-007A2 表征与光照

007A 获 ACCEPTED_WITH_CLARIFICATION，决策 STOP_FIXED_LOOP_DYNAMICS。完整 A4 为 20 次 block，单独 K2 和非递归联合各 16 次；旧全候选共享运行 28 次。 [007A 独立验收](https://github.com/xinnan369/anomaly/pull/14#pullrequestreview-6254050392)

研究交付通过有限例外验收（ACCEPTED_WITH_EXCEPTION）。P7 执行 STOP_PATH_P7。最大值融合下相对 P4 的主 ROI AP 仅增加 1.70 个百分点，区间跨零。P7 相对 P5 的四灯亮度对照也超出正常超阈率差的区间上界容差。[独立验收](https://github.com/xinnan369/anomaly/pull/16#pullrequestreview-6256040288)

Top2 在 P3/P4/P5/P7 四条预登记路径均通过合成主定位和正常对照门槛，增益集中在稀疏灯位，P7 在固定强度十灯场景反而下降 0.47 个百分点。证据限于重复使用的 59 个正常开发物件及几何合成干预。保留为待验证聚合假设。后续若获授权，优先用独立物件、独立场景或真实异常标注复验，并预登记密集异常及正常局部亮度对照。[报告](../reports/TASK-007A2-REPORT.md)

P10 的 B12、B4 和普通长层间方向联合保留为优先普通路径对照。新视角合成主场景的 mean/top2/max AP 为 64.85%/91.39%/97.99%，P7 为 64.45%/90.10%/95.44%。P10 单帧 12 次 block，P7 为 16 次。现有结果为已见开发物件上的描述性点估计，P10 对 P7 未预登记配对区间。[交叉结果](../results/path_fusion/README.md)

## 2026-12-09 · TASK-007A3 独立证据要求

先完成已知资产的物件身份及历史使用核验。现有 299 个正常训练物件均已有用途，699 个官方测试物件均已见，独立确认记 BLOCKED_INDEPENDENT_CONFIRMATION。P10/Top2、P10/Mean 与 P4/Top2 冻结为提出的比较，来自同一固定发布的可能复评只属于探索性。STOP_FULL_COVARIANCE、STOP_FIXED_LOOP_DYNAMICS、STOP_PATH_P7 维持。P2 必须另行授权。[A2 收尾验收](https://github.com/xinnan369/anomaly/pull/16#pullrequestreview-6259879335) · [冻结协议](../instructions/TASK-007A3.md)

## 2026-12-10 · TASK-007A3-P2 实证停止决定

P10/Top2 对同路径均值和 P4/Top2 的真实 Pixel AP 差为 +0.125 和 −0.212 个百分点，均未达到 +2 个百分点、7/10 同方向及 97.5% 区间下界为正的门槛。相对 P4/Top2 的 AUPRO@0.30 与 @0.05 也未达非劣性。长层差相对同外观双分支的宏 Pixel AP 为 −0.109 个百分点。停止以该冻结 P10/Top2 及长层差作为核心方法路线。保留光度、稀疏灯位和 AUPRO 的实测规律，真实缺陷结论限于已见对象。STOP_FULL_COVARIANCE、STOP_FIXED_LOOP_DYNAMICS、STOP_PATH_P7 维持。[执行报告](../reports/TASK-007A3-P2-REPORT.md)

## 2026-12-10 · P2 验收与 VICR 的证据边界

P2 研究交付 ACCEPTED_WITH_EXCEPTION。STOP_P10_TOP2 / STOP_P10_LONG_DELTA。掩膜与元数据的 I-AUROC 标签在 1,820 个视角不同，P10/Top2 正常物件超阈率为 11.5%。独立验收复算发布小表，外部字节及 GPU 结果仍依赖执行回执。[P2 独立验收](https://github.com/xinnan369/anomaly/pull/20#pullrequestreview-6272175036)

VICR-AD v2 的假设以同视角名义工况为条件。已有缓存覆盖足够提出正常原型，逐工况物理灯态、严格跨灯及跨视角对应、独立资产均缺证。对于未来检索，只允许 180 个 fit 物件，校准、开发和全部测试集均排除。保留既有停止决定。当前没有新模型实验或 TASK-008C 授权。[TASK-008B 报告](../reports/TASK-008B-FEASIBILITY-REPORT.md)

## 2026-12-10 · 008B 独立验收与 NRC-AD 停止门槛

008B 只读审计通过，原 VICR 路线为 REVISE。新 NRC-AD 假设重新预登记为跨物件正常参考匹配与目标工况条件预测。[008B 独立验收](https://github.com/xinnan369/anomaly/pull/22#pullrequestreview-6273649857)

TASK-008C 正常局部配准未通过固定门槛，决策 BLOCKED_ALIGNMENT。未执行特征缓存读取、正常拟合、校准、H1/H2 或异常评价。现有证据只报告固定几何诊断的覆盖与失败，不能裁定未经执行的机制。保持历史停止决定与独立确认阻塞。[执行报告](../reports/TASK-008C-NRC-MECHANISM-REPORT.md)

## 2026-12-10 · ST-NRC 正常机制

008C 独立研究验收为 ACCEPTED_WITH_CLARIFICATIONS，BLOCKED_ALIGNMENT 和 H1/H2 未执行结论保留。[008C 验收](https://github.com/xinnan369/anomaly/pull/24#pullrequestreview-6278567537)

008C2 依照 Issue #25 用同视角有限邻域检验正常参考约束代价，科研决策为 GO_NORMAL_MECHANISM，研究交付 ACCEPTED_WITH_EXCEPTION，正式报告补交待验收。[独立研究审查](https://github.com/xinnan369/anomaly/pull/26#pullrequestreview-6279637965) H3 未验证。共享位置和身份是有约束的匹配计算，旧的 STOP 与独立确认阻塞继续有效。[决策证据](../reports/TASK-008C2-ST-NRC-REPORT.md)

## 2026-12-11 · ST-NRC 已见真实缺陷

008C2 文档 ACCEPTED，科研范围维持正常机制。[008C2 文档验收](https://github.com/xinnan369/anomaly/pull/26#pullrequestreview-6280345681)

008C3 使用冻结后的已见测试物件，ACCEPTED_WITH_EXCEPTION，维持 STOP_FULL_ST_NRC。T2 仅作实用参照。[研究验收](https://github.com/xinnan369/anomaly/pull/28#pullrequestreview-6309341790)（COMMENT，非 GitHub APPROVE）。 [报告](../reports/TASK-008C3-ST-NRC-REAL-DEFECT-REPORT.md)

## 2026-12-12 · TASK-009A 定位差距

TASK-009A · [009A 研究验收](https://github.com/xinnan369/anomaly/pull/30#pullrequestreview-6309679121) ACCEPTED_WITH_CLARIFICATIONS，MIXED。ABC 数学损失主导，机制归因未定。 ABC 的有符号差达到门槛，但跨视角尺度与局部扩散均影响解释。保留 T2 参照，不据此选算法。 仅做已见集数学归因。保留旧 STOP、BLOCKED_ALIGNMENT 和 BLOCKED_INDEPENDENT_CONFIRMATION。[报告](../reports/TASK-009A-AP-DIAGNOSIS-REPORT.md)

## 2026-12-12 · TASK-009B 正常分数校准

[009B 验收](https://github.com/xinnan369/anomaly/pull/32#pullrequestreview-6309822644) ACCEPTED_PARTIAL / BLOCKED_C2_REGRESSION，维持 STOP_C6_STRUCTURAL_GATE。六类恒等于 raw，正向最多四类，H1/H2 未实测。连续轴与跨步轴求均值相差 3 ULP，严格比较发生翻转。保留原门槛和冻结代码。H1、H2 及风险护栏未判定。[报告](../reports/TASK-009B-SCORE-CALIBRATION-REPORT.md)

## 2026-12-12 · TASK-009B2 原生尺度风险基线

[009B2 研究验收](https://github.com/xinnan369/anomaly/pull/34#pullrequestreview-6309961659) ACCEPTED_WITH_CLARIFICATIONS / BASELINE_READY。原生回归及两项风险检查通过。只在各自原生单位严格比较。raw T2 为未来主要定位参照，旧 z T2 为次要参照。物件差异仅来自 Doll 一件，不能推断真实缺陷表现。保留全部历史停止和阻塞决定。[报告](../reports/TASK-009B2-RAW-BASELINE-REPORT.md)

## 2026-12-13 · TASK-010A 逐灯局部背景校正

STOP_NORMAL_RISK。L4 物件超阈率差的 95% 上界为 +6.67 个百分点，超过 +5 的限额。ACCEPTED_WITH_CLARIFICATIONS。同时保留 STOP_L4_STRUCTURAL_GATE。E3 NOT_RUN。七类全部逐灯系数为 1，L4 与固定系数 L2 在这些类别完全相同，严格正向最多三类。保留 raw T2 主参照，未改系数、保护比例、阈值或正向类别要求。[报告](../reports/TASK-010A-LOCAL-RESPONSE-REPORT.md)

## 2026-12-13 · TASK-010B 空间读出

MIXED。十类均值块和最大值块粗化分别使宏 Pixel AP 下降 1.3118 和 3.1371 个百分点。前者未达到预设的 1.4232 点门槛，二者均有背景混杂。研究验收 ACCEPTED_WITH_CLARIFICATIONS / MIXED。不据此选择灯位或插值方式，不推断真实高分辨率特征会提升。保留全部历史 STOP、BLOCKED_ALIGNMENT 和 BLOCKED_INDEPENDENT_CONFIRMATION。[报告](../reports/TASK-010B-READOUT-DIAGNOSIS-REPORT.md)

## 2026-12-13 · TASK-010C 多层空间匹配

STOP_NORMAL_RISK，E3 NOT_RUN。Mavg 在 Holder 新增两件超阈，物件风险差 95% 上界 +6.67 个百分点，超过 +5 的限额。研究验收 ACCEPTED_WITH_CLARIFICATIONS。采用普通三层等权均值作固定强基线。格风险通过不能替代物件护栏，不改选单层或尺度对照，不推断真实缺陷定位收益。[报告](../reports/TASK-010C-LAYER-MATCHING-REPORT.md)

## 2026-12-14 · TASK-011A 风险门槛可辨识性

RISK_GATE_AUDITED / THRESHOLD_SENSITIVE。三组历史风险区间复现，校准删件敏感范围均跨零。保留原停止决定，研究验收 ACCEPTED_WITH_CLARIFICATIONS。小样本最大值阈值下，正常物件风险未证不等于真实定位假设已被证伪。联合端点与固定 raw 判定分支两种未来方案仅供负责人决定。[报告](../reports/TASK-011A-RISK-IDENTIFIABILITY-REPORT.md)

## 2026-12-15 · TASK-011B 冻结物件判定和全样本定位

DECOUPLED_BASELINE_READY / GATE_COVERAGE_LIMITED。R0 漏检 94/499 件，十类宏物件召回 81.20%，宏区域覆盖 89.36%。[ACCEPTED_WITH_CLARIFICATIONS](https://github.com/xinnan369/anomaly/pull/44#pullrequestreview-6350357194)。未来主定位比较保留全样本分母，门控覆盖与拒绝式 AP 分列。物件判定恒等不代表风险改善，当前没有门控部署保证。[报告](../reports/TASK-011B-DECOUPLED-ENDPOINTS-REPORT.md)

## 2026-12-15 TASK-012A · 条件尾秩

全样本定位独立于物件判定。先按正常开发格风险放行，再按四项配对 AP、三项护栏联合判断。STOP_CTLE。全样本 Pixel AP 从 6.08013% 到 6.08746%，四项主比较均未达标，三项护栏通过。 不后验改选对照，已见集不得作为独立确认。[报告](../reports/TASK-012A-CONDITIONAL-TAIL-REPORT.md)

## 2026-12-16 TASK-012B · 空间信息对照

全样本定位独立于物件判定。先按正常开发格风险放行，再按两项配对 AP、三项护栏联合判断。STOP_INPUT_INFORMATION_CLAIM/REVISE。已见十类 Pixel AP 为 R0 6.08013%、R1 13.27137%、R2 13.57390%。R2 对 R1 的校正区间跨零，无法确认额外输入细节的贡献。 保留等网格对照，不把全部提升归因于高频信息，已见集不得作为独立确认。[报告](../reports/TASK-012B-RESOLUTION-INFORMATION-REPORT.md)

## 2026-12-18 TASK-013 · 多光照交错采样

[012B 复核](https://github.com/xinnan369/anomaly/pull/48#pullrequestreview-6383104563) ACCEPTED_WITH_CLARIFICATIONS。STOP_MIISPR_AP。M5 的设计方差低于直接抽样，已见十类 Pixel AP 为 14.10944%，低于同预算 M2 的 15.59786%。 M5 对 M0 校正区间跨零，停止候选，不事后改选 M2。[报告](../reports/TASK-013-MIISPR-REPORT.md)

## 2026-12-19 TASK-014 · 固定报警面积的空间排序

[013 复核](https://github.com/xinnan369/anomaly/pull/51#pullrequestreview-6411244754) ACCEPTED_WITH_CLARIFICATIONS。冻结 P=T(A,B)，按物件联合重排 12 个视角，保留原阈值与独立 R0 判定。GO_FIXED_AREA_EXPLORATORY。已见十类 P 的 Pixel AP 为 15.76569%，逐件报警面积与 A 恒等。相对简单阈值校准的实用优势未确立。 P−A 提高 2.19178 个百分点，P−B 仅通过非劣检验，P−V 区间跨零。不得据此推断部署性能或独立泛化。[报告](../reports/TASK-014-FIXED-AREA-REPORT.md)

## 2026-12-19 TASK-015 · 逐件报警面积上限

TASK-014 [ACCEPTED_WITH_CLARIFICATIONS](https://github.com/xinnan369/anomaly/pull/53#pullrequestreview-6420871293)，其探索性决定保留。TASK-015 STOP_BOUNDED_AREA_PRIMARY。C 对 Bcal 的宏召回 +0.66507 个百分点；C 对 P 的 Pixel AP 差 −0.14650，校正下界 −0.23980，未过 −0.20 非劣界。仅为已见集，待独立验收。 逐件面积约束有效，但新增召回集中于 Motor；不替换候选、不扩展实验。 [报告](../reports/TASK-015-BOUNDED-AREA-REPORT.md)

## 2026-12-19 TASK-016 · 固定逐视角报警面积的同灯配对

TASK-015 [ACCEPTED_WITH_CLARIFICATIONS / STOP_BOUNDED_AREA_PRIMARY](https://github.com/xinnan369/anomaly/pull/55#pullrequestreview-6421715567)，保留 LIMITED_SINGLE_CATEGORY，引用 #55 的 50% 召回勘误（不合并多档）。TASK-016 STOP_LOCAL_RANK。已见十类 J 相对 P 的 Pixel AP 增 +0.30607 个百分点（校正区间 [+0.07857,+0.49388]，8 类提升），未达 +0.50 点差门槛。逐视角面积恒等。 J 对组内置换有小幅增益，不换候选、不扩展实验。 [报告](../reports/TASK-016-PAIRED-LOCAL-CONTRAST-REPORT.md)

## 2026-12-19 TASK-017 · 连通重建

[PR #57 项目负责人评论](https://github.com/xinnan369/anomaly/pull/57#pullrequestreview-6422111649)为 ACCEPTED_WITH_CLARIFICATIONS，保留 STOP_LOCAL_RANK、014 的 P 基线及前序 STOP。BLOCKED_IMPLEMENTATION。正常开发集 J→R 连通域 1,530→1,236，开发通过；唯一 E3 因阈值键映射错误中止，无测试封印或科学裁决，不补跑。 缺陷保留与空间收益都未验证。只归档完成的 E0–E2 及失败日志；不改父版，不合并，不启动新任务。[报告](../reports/TASK-017-CONNECTED-RECONSTRUCTION-REPORT.md)

### 2026-12-19 · 补充授权后的第二次尝试

[补充协议](../instructions/TASK-017-RECOVERY.md)仅允许一次完整恢复。统一阈值字典，保留冻结算法及统计判据。远区 FP 净增量上限为 40,041，实测 35,010。STOP_CONNECTED_AP。首次 BLOCKED_IMPLEMENTATION，获补充授权后第 2 次完成十类 699 件。R 的 Pixel AP 为 16.07755%，相对 P 增加 0.31187 个百分点，低于 +0.50 门槛，保留 P。 R 对 J 的校正区间跨零，等面积 Q 的 AP 高于 R，碎片减少尚不足以支持连通重建的定位优势。已见集限制不变，不再重试。

## 2026-12-19 TASK-018 跨光照邻域条件匹配

[验收 #59](https://github.com/xinnan369/anomaly/pull/59#pullrequestreview-6423043807) 接受 TASK-017 的停止结论。P 的 19,247 个漏检正像素中，9,742 个属于 0–3 盏高响应灯组，R 在该组净少检出 71 个。由此提出在最近邻归约前检验其他灯的外围邻域能否约束偶然匹配。分组含选择效应。首次 BLOCKED_BASELINE_REGRESSION 已归档。授权恢复后 fit、校准通过，开发集 STOP_DEV_FRAGMENTATION（X 1,478 域，P 1,269 域，增加 16.47%）。E3 NOT_RUN。保留 P，待独立验收。 [报告](../reports/TASK-018-CONTEXT-MATCHING-REPORT.md)

等报警面积仅保证整件面积相等。X 将报警分散至更多视角，超过域数护栏。停止于正常开发集，不用其他对照替换 X。

## 2026-12-20 TASK-018 核心算法证据复核

保留 P 作为研究基准。以同灯正常近邻作局部评分，用真实平移后的重新编码改善排序，再按排序分配 A 的原分数。P 对仅插值的 U 在十类均提高，平均 Pixel AP 增加 1.619 个百分点。逐视角重排 V 相对 A 已增加 2.132 点。P 对 V 和直接平移平均 B 的增量区间均跨零，逐件面积恒等是 P 能给出的额外保证。18 件产品的逐件 AP 提高却在固定阈值下命中更少，故须分报两项结果。

原型和跨光照预测残差在早期 Synergy 消融中互补，稳定性加权的边际增量有限。本次不改变冻结算法、阈值、候选和停止结论。X 在正常开发集增加的 209 个连通域中，169 个来自两种方法原本均会报警的视角。没有 X 的测试集性能证据。[核验报告](../reports/TASK-018-CORE-VALIDATION.md) · [数据与复算](../results/core_validation/README.md)

## 2026-12-20 · TASK-019

冻结 C20 的配对目标、种子、预算、独立参照与分阶段判决。因云端 30 GiB 余盘门槛及 Windows 历史分数访问阻塞未运行真实阶段。P 继续作为研究基线；不得从合成验证推断实测增益。

2026-12-20 本机仅复查 E0。登记入口采用虚拟直方图，无法据此确认历史 ADEval 的实际调用兼容性。默认 CPU 路径上，合成 FP32 输入和 double 直方图类型冲突。CUDA 对强信号通过，对弱信号边界样例返回非有限值。保留冻结实现、正式门槛和 P，不切换后端、不替换非有限值、不推进真实阶段。[补充回执](../results/complementary_phases/e0-local.json)

TASK-019 E0 补充：明确未定义→AP→留九类→非劣→机制→护栏的优先级，单列晋级；仅允许合成，真实入口锁定。历史官方兼容性阻塞未被推翻。

TASK-019 第二轮 E0 仅修改审计。以逐格观测、资源和退出状态推导评价库结论，以逐件计数和配对权重复核阶段裁决。证据矛盾时拒绝采信。保持 P、20 张预算、指标与阈值不变。历史 BLOCKED_IMPLEMENTATION 未解除。

## 2026-12-20 · TASK-019 官方库复验

[新明细](../results/complementary_phases/e0-official-v3/metrics.json)显示修订 CUDA strong 的官方 .30 有限，但 52 项直方图不符合冻结的 51 项约束。保留完整数组和 ramp NaN，禁止裁剪或替换。CPU 设备冲突与 CUDA 积分兼容性须分别解决，需另行授权。保持 P 和原评价定义，真实阶段继续关闭。

## 2026-12-20 · TASK-019 E0 接口 v4

[实测](../results/complementary_phases/e0-interface-v4/metrics.json)支持按 50 箱加双端点保留 52 项，CPU 显式使用官方 iterative。224 strong 的 CPU/CUDA 差异超过容差，不能互换。CUDA 历史值原样保留。零高度段的几何积分为零，官方 NaN 仍阻断。候选未获正式采用，等待独立裁决，保留 P。

## 2026-12-20 · E0 v5 合成裁决

[实测](../results/complementary_phases/e0-stable-v5/audit.json)支持仅在确认首次非有限运算为固定库零高度段矩形比例 0/0 时单列稳定积分。有限 CUDA 原值不变，CPU 单列。首次采集错行拒绝记录保留。建议独立审查是否批准 CUDA 路径受控回放，当前未放行。

## TASK-019 · 正常护栏与缺陷评价分离

按[限定授权](../instructions/TASK-019-NORMAL.md)将 v5 接入合成评分循环。正常集只算报警和机制误差。C20 相对 P 少 251 域但多 3197 个报警像素，仍符合[预定上限](../results/complementary_phases/normal-v1/development/risk.json)。未按开发结果改切片或阈值。保留 P，不推断缺陷增益，E3 关闭。

## 2026-12-21 · [TASK-019 E3 准备](../instructions/TASK-019-E3.md)

沿用冻结 C20、P 和原统计门槛。仅将逐次评分证据改为流式保存，计分仍用 v5。正常数据的逼近误差不用于推断缺陷收益。

## 2026-12-21 · [互补采样的预算价值](../results/complementary_phases/e3-v1/summary.json)

20 张 C20 对 B40 的像素 MSE 为 B 的 15.17%。相对 B 的 AP 校正区间全正，但相对 R20、H20、V20 的普通区间跨零。不能把收益单独归给配对优化。相对 P 仅 5 类提高且背景误报多 407223 个像素，不替换 P。查询量只表示编码等价预算，不外推真实部署速度。

### TASK-020 · 拆开设计误差、定位和固定阈值误报

有限方向设计只论 fit 设计期望；真实逼近从封存小表计算，AP 区间沿用旧归档。固定阈值 FP 差不作因果归因；固定召回近邻风险另列。保留 P，不追加真实实验。[报告](../reports/TASK-020-PAIRING-ATTRIBUTION.md)。


## TASK-023：限制跨骨干推断

历史已见 M²AD 上，C20 比 R20 的像素逼近 MSE 比为 0.76723，但 AP 差只有 +0.00901 pp（95% 跨零）；这不是定位优势，也不是时延。S-reg4 缺少合规权重和正常冻结，交互/泛化均未定；保留 P。[效应表](../results/backbones_baselines/archive/ap_effect_macro.csv)。

## TASK-023 正常冻结补记（2026-12-23）

TASK-023 仅正常风险门通过，见[分项](../reports/TASK-023-BACKBONES-BASELINES.md)。保留 P，不据此宣称新骨干定位收益或推理加速。

## TASK-023 已见隔离阻塞补记（2026-12-23）

[已见输入阻塞](../results/backbones_baselines/seen-rgb-isolation-and-capacity.json)不构成 S 骨干的科学负结果。PatchCore 与 AnomalyDINO 只能登记为未评估；无已审阅作者桥接和原生等价性回执，不用权重或演示回调补数。保留 P。

## TASK-023 终态研究决策（2026-12-25）

保留 P；独立通过的十类 S 预测与独立标注来源门禁失败须分开。首个原生源经文件完整性和几何检查后不满足冻结二值取值，只能停止在真实标注准备前，不外推其他5079原件、不换 BILINEAR、不改期望总体量、不替入旧融合掩膜、不再次预测/标签准备/评分。S 同预算收益、B40 非劣、跨骨干交互以及新增作者基线均 NA，不作为性能负例或正例。历史 B 与基线只在相同覆盖档案解释；冻结 ADEval 63位 helper SHA 缺陷另列 BLOCKED，绝不修/跳过。等待独立验收，不改其他任务。[终态报告](../reports/TASK-023-BACKBONES-BASELINES.md)。


## TASK-023 灰度兼容后的科学口径决策（2026-12-25）

保留 P 和原预测封存；原 mode=L 的 uint8 灰度来源准入是编码兼容，而非选择新阈值。与预登记原作者 >0 一致，正式仍按固定 Pillow NEAREST 后逐灯 OR。实际三指标均超出固定历史总量；历史 BILINEAR 后 ==255 属不同算子，不能将其或旧掩膜替入以凑总量。当前试验只能裁定标签口径未复现，不能宣称 ViT-S 有效或无效，亦不能将标注差异解释为模型效应。AUPRO 摘要勘误仅合成能力通过，无真实分数。不得再调整口径/重试/评分；[证据](../results/backbones_baselines/io-recovery-v1/native-gray-v2/latest-terminal-status.json)留存。

## 2026-12-25 · #74 仅作事后双掩膜敏感性，不追认 #71

同一批 699 件 ViT-S 封存预测，H/N 下 C20 相对同预算 B 的宏 Pixel AP 分别 +0.3071/+0.3524 pp，各 9/10 类改善；两口径的 C20−B40 均达到 −0.20 pp 非劣界但点估计略低。两项差中差的校正区间均含零，不证明等价。 H/N 的正像素分别 88,383 和 282,328；绝对 AP、区域覆盖与 B/P 排名会改变。两口径的 C20 在 B40 之后，非劣不等于胜出。保留 P，不增加训练、推理或新基线。历史 ViT-B/H 只描述；因原抽样 seed 与 ViT-S/023A 不同，交互 CI 为 NA。[完整报告](../reports/TASK-023A-MASK-SENSITIVITY.md)。
