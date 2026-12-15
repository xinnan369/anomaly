# TASK-012A · 空间条件化多光照联合尾部证据定位

[授权原文](https://github.com/xinnan369/anomaly/issues/45)

## AUTHORIZED — 新定位算法假设，非旧候选重跑
以PR #44已验收head 0a64390affe7108ec23d258ad92b50258a97e5d5、base codex/task-011b-decoupled-endpoints 新建 codex/task-012a-conditional-tail-localization，独立stacked draft PR。先读AGENTS.md、Issue #43、[011B验收](https://github.com/xinnan369/anomaly/pull/44#pullrequestreview-6350357194)、011A、009A、009B2、010A/B/C及006B、P2、008C3验收。011B ACCEPTED_WITH_CLARIFICATIONS / DECOUPLED_BASELINE_READY / GATE_COVERAGE_LIMITED，R0漏94/499、639区域。新端点：全样本定位主评价，冻结R0仅并行物件对照，不作强制定位门控；同时报告实际门控代价，不宣称风险改善。所有历史STOP/BLOCKED及010A/010C E3 NOT_RUN保留，不复跑L4/Mavg/Mscale、C6、P10等停止候选。不改main/父分支、不合并/强推，父head变或已有执行者先核实。负责人自主授权，不自动执行后续。
文献启发（负责人已查公开页面，不授权执行方网络/下载）：M²AD Pattern Recognition 2026 DOI 10.1016/j.patcog.2026.113666，强调view-illumination synergy；INP-Former CVPR2025 https://openaccess.thecvf.com.cn/content/CVPR2025/html/Luo_Exploring_Intrinsic_Normal_Prototypes_within_a_Single_Image_for_Universal_CVPR_2025_paper.html 以图内正常原型抑制异常重构；COPOD ICDM2020 https://arxiv.org/abs/2009.09463 为经验尾部统计先例。本文候选不宣称copula首创、物理灯态或严格对应，也不同于已停全协方差、普通top2、L4局部扣除或C6逐视角仿射。假设：在同类别同视角有限名义空间邻域，真实异常的稀疏/密集灯位联合响应轮廓相对正常经验分布更罕见；保留raw幅值并作有界正常证据抑制，能改善全样本排序且不依赖物件gate。测试能否超出简单稀疏/密集及打破灯间依赖的对照，失败即停止。不声称本设计已具备独立原创性。
## E0 资产和冻结
仅授权读取008C2已登记30正常NPZ及008C3 120 test原分数NPZ/10目标包（raw T2 index2、diagnostics[...,28:38]逐灯、原mask/labels）、011B/009B2小表与历史强基线结果。先核对SHA、size、身份/视角/patch顺序、shape/dtype、非负有限及十灯均值对raw容差2e-6；固定180fit/60cal/59dev，fit LOO17参考、其他18参考，不能宣称交换性。699测试全已见，仅探索性。无新增模型前向、训练、特征读取/提取、匹配、RGB、新配准、合成异常、新下载/安装/网络探测(Git交付除外)。统计性打破灯间配对仅对正常归档内部索引排列，不构造异常样本。所有旧资产只读。冻结代码、方法、seed、输入绑定、预算、测试与决策后才读fit值；入口实际git rev-parse HEAD及冻结Git绑定、阶段seal、输出排他创建均硬检查。fit seal提交后cal，cal seal后dev，dev seal及定位正常风险通过后才读test值/掩膜；预检仅散列字节不解包阶段值。每正常阶段2h、test统计6h、单进程及CUDA allocated各8GiB、仓外新增10GiB、余盘≥10GiB，按类/批前后硬检查、真实峰值/耗时/失败；缺资产或预算BLOCKED，不缩减主统计。保留失败目录，不覆盖。
## E1 唯一主候选 CTLE 与固定对照
每类独立，每视角v、目标patch p，取合法r1 3×3名义格邻域N(p)，边界不wrap、不补值，所有灯共享邻域。18 fit身份字典序固定前9为A、后9为B，双向(A拟合/B参照、B拟合/A参照)，仅正常fit，非训练网络。对于每一方向：用A所有9件×N(p)的逐灯距离构建10个经验CDF。定义中秩F_A,l(x)=(.5+#(a<x)+.5#(a=x))/(1+9|N|)，范围(0,1)，e_l=-log(1-F_A,l)。所有B参考向量来自同一物件同一邻域格的完整十灯距离（每个分量均用目标p的同一A CDF），query为目标p原十灯。同一向量排序e_(1)≥...≥e_(10)，k固定{1,2,5,10}，t_k=mean前k。对B参考向量的每个t_k构建同样中秩经验CDF G_B,k，J_k=G_B,k(t_k(query))。这是相对正常的经验秩，不是校准p值、真正联合尾概率或独立观测证明。J=max_k J_k，双向J取均值；最终S=d*(.5+.5*J)，d为权威raw T2，不以重算灯均值替换；有界保留≥0.5d、≤d，不能保证全局排序或真实缺陷不被抑制。
固定对照：C0 raw d；C1同式但只用J_10（密集）；C2只用J_1（稀疏）；C3用相同J=max及相同两方向但B参照灯间对象配对打破：按B身份字典序，灯l=0..9的参考向量第i对象取B[(i+l) mod 9]同一邻域格该灯，A的边际CDF不变，每灯每格边际多重集保持；灯0和9移位相同如实注明，此对照只破坏部分对象级依赖，不是完全独立null，也不产生缺陷样本。C4唯一主候选CTLE上述真实联合向量。C3仅对照不作可选候选。不得更换k、邻域、权重、秩、切分、挑灯、阈值扫描、挑方法或加候选。报告边界样本数、CDF ties/饱和、J各k、主/对照分数及因子、灯间配对完整性、运行复杂度；虚拟测试覆盖中秩ties和极值、常数、空间边界、排序与topk、双向切分、排列边际不变、真实/打破配对差、raw保护范围、无数据泄漏、严格阈值、整件AP/预算。预查数学恒等于必需对照≥4类导致7/10正向结构不可达时STOP_STRUCTURAL_GATE；有限样本相等不推成全域恒等。
## E2 正常定位风险
每方法仅60cal定原生patch阈值（每件3072格上阶P99，6件最大，strict>），C0严格继承009B2原阈值且回归；固定59dev全物件，报告逐件/类/宏格超阈率、来源、计数、新增/解除，10000次seed420120类内整件共权，C4−C0风险差95%上界≤+1pp才进入E3，失败STOP_NORMAL_LOCALIZATION_RISK。所有方法物件判定均独立走同一原生raw（完整15方法维max/mean/index2）及原R0阈值，必须与旧逐件分数/边界/布尔完全一致，不对S新定物件阈值，不将恒等称为安全改善。此为新定位研究，不豁免任何旧停止。另报正常224风险如可从相同图无新增数据计算；不以dev选方法。cal/dev已见、6件非名义FPR保证。
## E3 仅E2通过后的完整真实探索性评价
699件200正常499异常，12视角10灯，8388融合视角、420876288px、88383阳性、5681区域、1820标签分歧，实际复核；mask仅用于评价。所有图同008C3 FP32 bilinear224 align_corners=False；C0逐类AP/AUPRO回归011B/010B≤1e-7。原生patch风险及正常224像素同数值阈值（评价扩展），全样本Pixel AP精确非插值、ties整组、类别内池化十类等权；AUPRO.30/.05 P2/ADEval8连通50bin（固定分箱bootstrap非动态）；历史INP 8.926536% AP、B6、Dinomaly仅非等预算参照不作赢家选择。4项主比较C4−C0≥+.50pp，C4−C1/C2/C3各≥+.20pp；每项≥7/10正向且Bonferroni双侧98.75%区间下界>0。10000次seed420121类×官方正常/异常分层整物件配对共权，复用精确正阈值AP累计表及Bird/Car原点/draw0/9999独立排序核验；不分箱AP、不抽像素、不降抽样。C4−C0护栏AUPRO.30/.05差95%下界≥−1pp，正常224像素超阈差95%上界≤+1pp。物件分支严格恒等及011B原gate回归，报告全样本及同gate拒绝式/条件AP、所有阳性分母、区域覆盖、漏检与正常FPR；拒绝式仅描述，不作主要成功条件。固定全样本正常件像素FPR与全部背景FPR 0.1/1/5%预算下recall/PRO，两种分母并列（ties不可拆）。附009A 14px A/B/C/D损失及7/28敏感性、匹配召回FP、tiny/small/large、去Doll、非空视角within AP、灯位k响应统计（只作数学/机制描述，不用标签调方法）。若B/C误报不降或主候选无法胜过依赖破坏对照，不主张联合结构机制已证；若与历史强参照仍差距大如实报告。原风险与定位失败不可混为一谈。缺精确统计INCONCLUSIVE。
## E4 决策交付
GO_CTLE_EXPLORATORY仅4主比较及所有护栏、回归通过；否则STOP_CTLE / STOP_NORMAL_LOCALIZATION_RISK / STOP_STRUCTURAL_GATE / INCONCLUSIVE或BLOCKED（按实际阶段）；不能后验改选C1/C2/C3。即使GO只说明已见集上的定位增益，尚非独立确认、生产验收或首创。未过E2则E3 NOT_RUN。交付instructions/TASK-012A.md、reports/TASK-012A-CONDITIONAL-TAIL-REPORT.md、results/conditional_tail/README.md，冻结配置、实现/单测、资产/阶段seal、fit统计、正常阈值/风险、（通过后）真实逐类/逐件/宏与精确区间、诊断、资源/失败/外部hash和复算命令。仅小表Git，不提交图像/权重/大数组/隐私；同步六状态文档011B验收及012A结论，保护历史非状态blob；独立stacked draft PR精确SHA后停止等验收，不合并、不自行启动后续。


## 预登记实现细节

- CPU 读取 FP64，CUDA FP64 排序与二分。按合法邻域大小分组，逐视角处理。同格内先按局部字典序身份，再按行优先位置展平。先逐方向取四项最大，再合并两个方向。fit 的统计仅作内部数值诊断，后续仅使用封存的 fit 字典。记录每个灯的边际秩并列与饱和、每个 k 的秩及控制因子。饱和指达到经验秩在该样本量下最高可能值。
- 物件排序沿用正常角色清单与 011B 逐件表，严格验证与视角回执及原掩膜摘要的绑定。10 类按字母序从指定种子派生 10 个 PCG64 子流，正常阶段多项式抽样，测试按 P2 正常后异常分层。整件共同权重，批 128。双侧区间用线性分位数 .025/.975 及 .00625/.99375，按 draw 类等权，去 Doll 仅描述。条件 AP 缺分母为 NA。
- 区域分层记录原生阈值扩展到 224 后的区域平均覆盖和至少一半面积命中率。全样本工作点沿用 011B 但全开，正常件像素与全部阴性像素两套分母单列。B 和 C 取 14 px 分解、匹配召回各档并列报告，不作为调整分数的依据。
- 预计测试图栈每类每方法约 161 MiB，按方法释放；三类邻域每视角最多 196×81 个参考向量，逐视角计算。预计仓外新增 <1 GiB，正常各阶段 <30 分钟，测试 <2 小时，硬限制按授权。阶段入口由 WSL 调用 Windows Git 核对实际提交、工作树、冻结对象与前序回执。
