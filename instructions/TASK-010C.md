# TASK-010C · 冻结多层空间近邻匹配的表征判别对照

[负责人指令](https://github.com/xinnan369/anomaly/issues/39)

## AUTHORIZED — 负责人自主决策；固定表征对照，不宣称新算法
基于 PR #38 已验收 head 5ed6377aa79d9c1cb8a81acc4aa246567b31f60b，base codex/task-010b-readout-diagnosis，新建 codex/task-010c-layer-matching，独立 stacked draft PR。先读 AGENTS.md、Issue #37、[010B验收](https://github.com/xinnan369/anomaly/pull/38#pullrequestreview-6319707460)、009A/009B2/008C2/008C3报告及验收。010B ACCEPTED_WITH_CLARIFICATIONS/MIXED；不批准448或新模型前向；010A STOP_NORMAL_RISK/STOP_L4_STRUCTURAL_GATE、E3 NOT_RUN、009B及所有旧STOP、BLOCKED_ALIGNMENT、BLOCKED_INDEPENDENT_CONFIRMATION保持。父head变化或已有执行者先核实。用户授予负责人自主决策，Codex不得自行推进后续任务。
研究目标：在相同16×16空间网格、参考物件、独立灯位和邻域匹配下，分离Block4/8/12表征差异与普通多层互补性。010B raw T2 AP6.080133%、AUPRO.05 73.533186%，INP AP8.926536%、AUPRO.05 69.057875%，非等预算参照；不能以旧z T2 AP3.919642%为主要增益门槛。本轮属于必要强基线研究，不是已证原创性；普通多层匹配已有先例。
明确仅本轮授权在现有DINOv2 FP16 B4/8/12缓存上新增冻结近邻距离计算（不重新提特征），正常阈值及一次已见测试探索性评价。禁止新增实验下载、安装、网络探测、模型前向、特征提取、深度训练、合成异常、新配准、新网络、参数搜索、后验选层或改权重；不复活历史失败方法。Git交付除外；历史资产/结果只读，不改main、父分支、不合并/强推。699件test均已见，不能宣称独立验证/SOTA。

## E0 冻结及输入
使用008C2/008C3已核验20份train/test NPY原三层（4/8/12）缓存、FP16→FP32逐patch L2归一化，核对完整SHA、长度、头、层/身份/视角/灯/patch顺序、有限值和旧范数容差.005。身份180 fit、60 cal、59 dev固定，fit留一17参考、cal/dev/test18；gamma用180 fit（每类18）固定。绑定008C3已有normal/test raw T2、原逐灯距离、009B2阈值和010B AP/AUPRO、原掩膜/排序/receipt。先提交协议、实现、虚拟测试、资源/种子/方法/统计冻结；fit seal提交后才cal，cal seal提交后才dev，dev seal及风险通过后才进入test。不得基于dev或test变更方法。完整SHA可先读字节作预检，未到阶段不得访问对应分数值、特征内容或掩膜。资产不齐即BLOCKED，原记录不可替换。
资源：优先沿用原CPU/NumPy OpenBLAS4线程及64patch分块、可复用已有WSL统计GPU；允许原缓存按类/层/视角流式，禁止构建全库全距离矩阵。先估计计算、磁盘；每正常阶段2小时，test匹配6小时，统计4小时，单进程8GiB、仓外新增20GiB、余盘≥10GiB；每类、视角、抽样批前后硬检查，记录峰值RSS/GPU allocated/实际IO与耗时；未测整机峰值或独占GPU须注明。正常fit仅计算新层gamma/分数；无需008C2错配/联合分支或重复所有距离。若预算不够按BLOCKED_RESOURCE交付，不减对象、层或主统计。断点续跑仅在冻结代码/输入/已完成SHA一致时，失败独立目录留存。虚拟测试覆盖距离归一、合法r1无wrap、边界及中心、LOO、penalty、正仿射、同层融合恒等、历史T2 FP32归约、严格阈值/并列、精确AP/Bootstrap；真实test前可记录纯工程修复，不调整数学。

## E1 固定匹配和多层对照
对每层b∈{4,8,12}、每类c、视角v，严格使用原st_nrc_math.squared_distances与st_nrc_run.gamma_for语义。gamma_{bv}=.05×max(同层fit在同patch同灯全部有序不同参考物件对的平方L2中位数,1e-6)，float32惩罚gamma||u||²，r1合法3×3；fit query排除自身，gamma仍全18拟合（继承008C2），cal/dev/test固定18参考。逐灯在同类同视角、同灯的参考身份与合法位置上独立求min，十灯float32等权均值，再存FP64（继承原T2）。无跨灯/跨层共享参考约束、不引入新校准z、topk或局部扣除。Block8 B8 以已归档raw T2及原逐灯为权威，不重做全量匹配；先在每类fit、cal、dev的预定首物件首视角及test允许后首物件首视角按同算法小样本回归原Block8 gamma、逐灯及raw（≤2e-6距离容差，若分数排序/阈值不符停止；不得用新算值替换B8）。实际匹配仅新增B4与B12。报告同一参考、缓存层及匹配计算开销；层数增加不等预算，不能称免费收益。
固定方法：M4单层B4；M8原始B8/T2；M12单层B12；Mavg=(M4+M8+M12)/3 唯一主候选，raw单位FP64等权；Mscale固定类别共享尺度对照：从每层18 fit LOO object-view patch均值的全物件全视角中位数取 s_b≥1e-6，Mscale=s_8×mean_b(M_b/s_b)，同一类别所有视角共同正比例，避免旧逐视角标准化；只作预定描述性敏感性，不可事后替代Mavg。附历史旧z T2及B2/B6/INP/Dinomaly小表，明确不同方法、训练规模及预算。不得追加候选、学习权重、按类挑层。所有方法独立正常阈值，M8旧阈值不改。拟合阶段报告层尺度、gamma、raw图和逐灯统计、每层参考存储/计算；结构门槛检查Mavg对每个必需对照是否有数学恒等≥4类导致7类正向不可达（不能只查有限fit样本近似相等而推断全输入恒等），如成立STOP_STRUCTURAL_GATE。普通层互补性不等于原创。

## E2 正常基线/风险
仅60 cal定M4/M12/Mavg/Mscale的原生patch阈值（每件3072 patch上阶P99，6件最大）和物件阈值（12视角峰值均值，6件最大），严格>，来源与边界计数。M8直接继承009B2原生阈值、原完整方法维max/mean/索引2，复算全cal/dev物件分数、patch count、布尔。新方法采用冻结FP64 12视角峰值顺序累加/12；分数等价不能替代严格判定，不用epsilon/nextafter或>=。每类6cal不保证名义FPR。校准封存后评59 dev，逐对象/类/宏patch及物件超阈、计数、新增/解除、视角分布。10,000次seed420104类内整件配对共权，Mavg−M8正常patch/物件差95%区间上界≤+1pp/+5pp才允许进入E3；若失败STOP_NORMAL_RISK，不读test内容，不改变门槛；风险通过仅是安全条件。Mscale等只描述不挑赢家。报告原有299归档逐灯值与新匹配结果来源，17/18参考差及已见正常数据限制。

## E3 仅E2通过后的固定真实探索性评价
完整699件200正常/499异常，12×10，8388融合视角、420876288px、88383阳性、5681区域、1820标签分歧按资产实际复验。读取原同一union mask、历史排序并核对SHA/逐视角绑定。标签不进入匹配或融合。全部方法原16×16→FP32 bilinear224 align_corners=False；M8逐类AP与010B raw T2误差≤1e-7、AUPRO口径一致。原生view max、object 12view峰均值；O-AUROC官方物件标签、I-AUROC mask/metadata双口径；Pixel AP类内所有224像素池化精确非插值，十类等权；AUPRO .30/.05沿P2/ADEval 8连通、50-bin，固定分箱bootstrap不是动态重分箱；正常224像素使用原生阈值是评价扩展，另报原生patch，正常物件同固定阈值。既有INP等只作历史非等预算参照。
主三比较Mavg−M8、Mavg−M4、Mavg−M12；分别≥+.50pp、+.20pp、+.20pp，且各≥7/10正向类，Bonferroni双侧98.333333%区间下界>0。10000次seed420105类×正常/异常整件配对抽样，共享对象权重；复用P2精确正阈值AP（并列整组，不像素抽样/分箱/逐件AP均值），虚拟及Bird/Car原点和draw0/9999直接核对。缺精确CI则INCONCLUSIVE，不降低抽样。Mavg−M8护栏AUPRO.30/.05和O-AUROC差95%下界≥−1pp，正常224像素/物件差95%上界≤+1pp/+5pp。报告所有逐类、宏、区间、方向、有效draw、权重hash；Mscale仅描述性。固定附诊断：009A的14px A/B/C/D数学损失、7/28敏感性、匹配召回组FP、非空视角within AP、同方位AP、去Doll、tiny/small/large区域及峰距；不得依据标签改变匹配。重点比较B/C远端误报与原生正格排序（共同union mask不是灯可见性）。诊断非因果。
GO_MULTILAYER_BASELINE仅当三项主AP及所有风险/定位护栏通过，表明多层互补可作为更强自研基线，不是原创算法；若仅某单层更高，固定报告、不后验宣布赢家或重选主候选；主门槛不通过STOP_MULTILAYER_CLAIM/REVISE；缺资产或区间BLOCKED/INCONCLUSIVE。若正常风险未过不跑真实，E3 NOT_RUN。即使通过，独立确认仍受阻；不准新forward、下载或后续任务。

## E4 交付
instructions/TASK-010C.md、reports/TASK-010C-LAYER-MATCHING-REPORT.md完整主体、results/layer_matching/README.md、冻结配置/代码/单测、20缓存及归档绑定、B8回归、fit gamma/尺度、cal阈值/来源、正常风险/CI、阶段封印、（若E2通过）真实逐类/对象/宏/主效应/护栏/分组诊断、资源/失败记录/外部hash及复算命令。仅小表入Git，不提交权重、图像、大数组或隐私信息。六状态文档同步010B验收与010C结论，历史非状态blob不变。提交独立stacked draft PR及精确SHA后停止等验收。不得合并、启动新任务或改变历史结果。

## 执行前固定的细节

- E0 只核验字节、元数据及历史绑定。按约 141.3 GB 缓存、历史读取速度 170 MB/s 估计约 14 分钟，逐层每次仅载入单视角参考和一批查询。两新层共 4,320 / 1,440 / 1,416 / 16,776 个物件视角。按历史完整核每次约 0.44 秒作粗估，依次约 32 / 11 / 11 / 123 分钟，另计 IO。统计参照 010B 约 14 分钟。估计仓外新增小于 2 GiB。E0 单独设 2 小时限制。禁止突破上文硬预算。
- Mscale 每类每层先在每件每视角的 256 格上求均值，再对 18×12 个值取中位数。以 4、8、12 顺序做 FP64 运算。三种单层都是独立输入，固定均值公式不存在对任一单层的结构恒等。B8 的排序按首物件首视角 256 格 stable argsort 核验，阈值按原生严格大于检查。
- 种子按类别字母序派生 SeedSequence 子流。正常开发集每类内等概率多项抽样，类别等权。测试按类内正常和异常分层。整件共同权重，批 128，线性分位数，95% 双侧取 .025/.975，三主比较取 1/120 和 119/120。A/B/C/D 和正格诊断沿用 010B。区域按所在视角首峰和区域像素统计，空组 NA。每次仅运行获准阶段，使用新目录，前序封印检查通过后才可执行。
