# TASK-014 · 固定逐件报警面积的多光照异常定位

[授权原文](https://github.com/xinnan369/anomaly/issues/52)

## AUTHORIZED · TASK-014 | 固定每件报警面积的多光照平移排序定位

按项目负责人的既有工作流授权原实验机 Codex 在本任务范围内执行至独立 stacked draft PR。先读 AGENTS.md、instructions/CURRENT_TASK.md、本 Issue、TASK-011A/011B/012B/013 报告和 [PR #51 独立验收](https://github.com/xinnan369/anomaly/pull/51#pullrequestreview-6411244754)。本 Issue 为本次执行与预登记依据。

### 0. 范围与版本

- 父分支 `codex/task-013-multi-illumination-residual`，唯一父提交 `8f99a52f3a8279fb3cf076529fc07b9f796e8baa`。在该 SHA 建 `codex/task-014-fixed-area-localization`，PR base 为上述父分支。核对干净工作树、远端精确 head、无并行执行者或冲突输出。有冲突停止报告，不覆盖、不强推、不修改或合并父 PR。提交和 PR 使用既有 GitHub 工作流。
- 只用已归档分数和原有身份、掩膜、指标资产离线复算。实验资源新增下载、网络探测、安装、训练、RGB 读取、特征提取和近邻重匹配均为 0。可用原 GPU 做指标计算。保留所有既往 STOP/BLOCKED/NOT_RUN，尤其 013 为 ACCEPTED_WITH_CLARIFICATIONS / STOP_MIISPR_AP，013D BLOCKED_EXTERNAL_ASSET、013E NOT_RUN。不得变体化续跑 M5 或其他停止候选。
- 这是新的已见集分析授权，允许在 E3 一次性读取封印的 test 分数、标签与掩膜做下列预登记评价。所有 699 件均已见。不得以任何结果声称独立确认、首创、SOTA 或部署通过。禁止基于本轮结果追加候选、调权、改阈值或改分组。

### 1. 科学问题与先验依据

从父 PR 的 test-effects.csv、test-diagnostics.csv、test-objects-*.csv 复算，M0=R2，M2 为原随机 3/3/4 分组的 20 次普通逆对齐平均。

| 口径（十类等权） | M0 | M2 |
|---|---:|---:|
| 类内全像素池化 AP | 13.57390% | 15.59786% |
| 有阳性掩膜的物件逐件 AP 类均值 | 15.25887% | 20.06687% |
| 非空视角逐视角 AP 类均值 | 22.77674% | 31.72625% |

431 件有阳性掩膜，396 件逐件 AP 提高。三种 AP 的权重与负样本集合不同，不能相减归因。M2−M0 的 D7 全排序损失只减少约 0.00724 个百分点，不能把 +2.02396 个百分点的 AP 增益全部归于边界。M2 的正常像素超阈差 95% 上界在 dev/test 分别为 +0.13209/+0.11130 个百分点。按 M5 原 +0.10 护栏会超出。TASK-011A 已发现每类 6 件校准时阈值可能敏感。

**主问题**：能否保留原 R2 每件物件的分数分布和报警面积，用平移多灯观测改善空间排序，在不增加正常像素总报警面积的前提下，提高真实缺陷覆盖并保留 M2 的 AP 收益？分开检验物件内排序、跨视角分配和物件间分数分布的影响。

**相关工作与贡献边界**（负责人已查阅，执行端无需联网）：
- [Coltuc 等，IEEE TIP 2006](https://pubmed.ncbi.nlm.nih.gov/16671295/) 已提出精确直方图规定化并讨论离散并列值。[Schefzik 等](https://arxiv.org/abs/1302.7149) 已研究按外部秩重排边际样本。重排原理本身已有先例。
- [Docherty 等](https://doi.org/10.1002/aisy.202501094) 采用 DINOv2 平移、逆对齐与平均。[Shanmugam 等，ICCV 2021](https://openaccess.thecvf.com/content/ICCV2021/papers/Shanmugam_Better_Aggregation_in_Test-Time_Augmentation_ICCV_2021_paper.pdf) 研究增强聚合的收益和损失。
- [EfficientAD，WACV 2024](https://openaccess.thecvf.com/content/WACV2024/papers/Batzner_EfficientAD_Accurate_Visual_Anomaly_Detection_at_Millisecond-Level_Latencies_WACV_2024_paper.pdf) 用验证集分位数校准不同异常图。[M²AD](https://doi.org/10.1016/j.patcog.2026.113666) 提供视角与光照耦合背景。
- 本轮可检验的贡献是多灯平移排序在逐件固定报警面积下的缺陷定位价值、精确计数归因及跨视角代价。不得把经验计数相等写成独立概率校准、所有误报风险相等或硬件提速。

### 2. 唯一候选 P 与数学约束

每件物件的 12 个视角均保留，按父版顺序组成 N=12×224×224=602112 个像素。先使用父版 miispr_math.pixels 读取各自原生图，得到 FP32 的 A=M0、B=M2。严格使用 M2 的随机分配和父版 63² 节点、3.5 中心/间距、夹紧及双线性读出。不得先在原生格重排再放大。一次只使用一个查询物件，不依赖其他测试样本、标签、mask、门控、类别阈值或测试总体分布。

定义 T(X,Y) 为保留 X 的值、采用 Y 排序的算子。物件内以 (Y_i, X_i, i) 字典序升序求置换 π，i 按视角、行、列展平。令 T(X,Y)[π(j)]=sort(X)[j]，不做分位插值、加噪、裁剪或平滑。出现非有限值即阻塞。唯一主候选 **P=T(A,B)**。原 M2 的 20 次编码已含 M0 的 10 次，P 在此基础上只新增排序与赋值。完整物件到齐后才能输出。

1. 给出交换论证，说明 P 在 X 的全排列中最大化与 Y 的内积、最小化平方距离。最优排列可能不唯一。它不优化带标签 AP。
2. 任意 t 下，每件 count(P>t)=count(A>t)，包括阈值并列。由此对正常件总报警像素数、任一像素触发与最大值均恒等。逐件逐元素比较排序后数组，必须完全一致。对异常件同一 t 有 ΔFP=−ΔTP。主阈值继承 A 的原 32² 原生阈值，直接作用于 224 分数，禁止再拟合 P。P 没有独立原生格，禁止虚构其原生格风险。
3. 该恒等式不限制单视角、连通域数量/最大面积、报警位置及异常件空掩膜视角的负担。B 的并列可能被拆分，A 的并列可能合并 B 的次序。报告并列规模和跨阈值并列块，不能宣称 P 的逐件 AP 必与 B 相等。
4. 给出精确 AP 差核验。每类以 A/P 阳性得分的降序去重并集为阈值 t_j，K_j 为两法共有的分数 ≥t_j 的像素数，T_mj 为相应累计 TP，初始 0。若正像素总数为 L，AP(P)−AP(A)=Σ_j[(T_Pj−T_P,j−1)T_Pj−(T_Aj−T_A,j−1)T_Aj]/(L K_j)。与独立累计结果差 ≤1e−10。AP 累计用 ≥ 且同分整组，固定阈值报警用严格 >。

### 3. 冻结对照与归因

|代号|固定定义|检验内容|
|---|---|---|
|A、B|父版 M0、M2|原始基线与强参照|
|P|T(A,B)，整件 12 视角共同排序|唯一主候选|
|Q|T(B,A)，整件|反向交换，保留 B 的分布|
|V|每个视角独立 T(A_v,B_v)|限定各视角面积，隔离跨视角重新分配|
|S、U|下述仅插值反事实 S 及 U=T(A,S)|在同一面积约束下检验真实平移测量的增量|
|Bcal|沿用 B 的原分数，仅在 cal 上匹配 A 的总报警面积|简单阈值对照，检验重排能否超越仅调阈值|

- 记 f 为类内池化 AP。四格 A/P/Q/B 分别对应两种分布×两种排序。报告排序平均差 [(f(P)−f(A))+(f(B)−f(Q))]/2、分布平均差 [(f(Q)−f(A))+(f(B)−f(P))]/2、交互 f(B)−f(P)−f(Q)+f(A)。前两项之和核对 f(B)−f(A)。另报 V−A、P−V。仅描述这些确定性替换的效应，不宣称真实因果或严格独立。
- S 使用父版 M2 完全相同的随机分组、平均和插值，但把各灯的真实平移图 Y_l^s 换成同灯未平移图 lift(base_l)[slot(s)]。基础均值用历史 M0 原生数组，余下步骤保持一致。S 不使用真实平移值。P−U 是真实测量相对插值替代的增量，不单独识别 DINO、匹配和边界效应。
- 额外两个限定诊断只复用父版分数。**Bbal** 仅把 B 改为 #51 M5 冻结分组，仍按 20 张等权平均。**B40** 对 10 灯×4 相位各图逆对齐后等权平均（各相位十灯均值权重 1/4）。对照历史 M4−B、M5−Bbal、M1−B40 及 Bbal−B。前 3 对分别共享确切输入，历史 M1/M4/M5 只读父版原生图，不重做抽样优化。均非候选，无论表现不得替换 P。
- Bcal 对每类六件校准物件，用 A 的原阈值得到合计 K 个报警像素。以同类六件 B 全部 224 像素的第 K+1 大分数为阈值，严格 >，并列时取可达且不超过 K 的最大报警数。K=0 用最大值，K=总数用小于最小值的相邻有限值。记录预算差，不拆并列。Bcal 和 B 的 AP 必相同。不得按 dev/test 再匹配或按类挑选方法。只用于固定工作点比较。Q 用 B 阈值，V/U 用 A 阈值。S、Bbal、B40 仅做排序指标诊断。

### 4. 阶段、资源和失败处理

**E0 冻结与虚拟测试。** 测试数组、标签和掩膜在 E3 前不读，允许读父版公开报告、代码、封印和摘要清单。先提交 instructions/TASK-014.md、绑定清单、代码、统计裁决、预算、单测与复算命令。核验父版 Git 对象及输入账本。直接从各阶段 seal 的 attempt 与 external 定位仓外 *-native.npz、*-lights.npz，核验消费文件的 bytes/SHA-256，按阶段解封。核对设计、类别、物件 ID/顺序、灯号、视角、数组键、dtype、大小、角色与文件对应关系。原盘曾发生 I/O 错误，只读使用；读错、哈希不符、身份不清或缺失立即 BLOCKED_ASSET，保留日志，不修盘、不换数据、不重编码。父目录和旧结果原样保留。

单测覆盖常量图、随机并列、逆序、单峰、跨视角移动、错位索引、非有限值、不同对象隔离、T(X,X)=X、穷举小排列最优性、阈值等号、预算两端、AP 并列及反例、B 与伪移位替代及 20/40 权重。验证当真实平移全为插值预测时 B=S，S 一般不等于 A。按阶段提交 seal 并检查父链/代码/干净工作树，每阶段排他输出，不覆盖。阶段耗时硬限 E0+fit 4h、cal 2h、dev 2h、test 12h，单进程 RSS 和 GPU allocated 各≤8 GiB、仓外新增≤20 GiB、余盘≥30 GiB。按类/物件分块，指标按方法流式，避免全类全方法同时驻留。计时、内存、磁盘先探针再执行，超限 BLOCKED_RESOURCE，禁止缩样、缩视角、缩方法、改统计次数。

**E1 fit / calibration。** 180 fit 只做实现回归、20/40 输入一致性与资源探针，无学习。60 cal 复核 A/B 的原生 P99 higher、每类六件最大和阈值来源，冻结 Bcal。A/B 以历史 native 为评分依据，另从十灯原相位和冻结分组回放 B，使用父版原生 M0 均值和原运算顺序，核对原生图（最大绝对误差 ≤2e−6）及阈值，禁止用回放替换历史基线。若使用 GPU，记录同步并拆分归档读取、224 读出、排序赋值和评价耗时。明确离线后处理时间与真实在线编码/参考库时间的区别。

**E2 development。** 59 件正常物件复核 A/B 父表逐件计数和宏值。逐件核对 P/V/U 与 A、Q 与 B 的分数多重集、阈值报警总数，V 另核对每视角，P−A 共同像素率差及其配对区间必须精确为 0，任一不符 BLOCKED_INVARIANT。报告每件新增/解除、空报警视角转为有报警的数量及逆转数、每视角八连通域数和最大域、七像素外沿误报、Bcal 风险及相对 A 的区间。Bcal 不参与放行或候选选择。以上回归、封印和资源通过方可提交 dev PASS，解封 E3。

**E3 一次性已见集评价。** 使用父版同一 699 件、200 正常/499 异常、8,388 视角、420,876,288 像素、88,383 阳性、5,681 区域。按父版身份与摘要只读加载 test4 及既有 *-targets.npz 的 objects/masks/labels/metadata，不调用会读取 RGB、模型或重新匹配的旧入口。先核验 A/B 每类 AP 与父表绝对差 ≤1e−7、A/B 的正常计数、AUPRO .30/.05（同父版 50 箱、八连通、重采样固定分箱，绝对差≤1e−7）、B 的回放及历史参照身份。重排只接触本件无标签分数，独立评分模块才可用标签。重复 E2 恒等核查覆盖所有测试件。回归失败 BLOCKED_BASELINE_REGRESSION，恒等失败 BLOCKED_INVARIANT，不发布候选胜负。物件分支沿用 R0 原判定和 009B2 阈值，核对 20/200 与 94/499，主定位对所有物件开放。

### 5. 统计与裁决（首次真实运行前固定）

- 主指标为十类等权、类内完整池化 Pixel AP。复用父版精确正阈值整组累计，确保并列时正确，至少两类核对独立直算及两次抽样。逐件 AP 仅 431 件有定义，逐视角仅 3260 个非空视角有定义，均仅作诊断。按原 011B/013 口径报告门控覆盖、条件与拒绝式 AP。
- 配对 bootstrap 10,000 次，按类别字母序使用父版 SeedSequence 子流，dev seed 420122 类内整件，test seed 420123 类内正常/异常分层整件重抽，同一物件的 12 视角、全部灯和所有方法共享权重。核对父版封印权重。逐类后宏平均，线性分位数。两项主 AP 比较采用 Bonferroni 双侧 97.5% 区间 [.0125,.9875]。其他指标双侧 95% 仅作护栏和描述，未校正不得冒充主检验。分母为零记录未定义，任何主检验或护栏抽样无法定义则 INCONCLUSIVE，不删抽样。
- **两项主 AP 门槛同时满足**：① P−A ≥+0.50 个百分点，至少 7/10 类正向，校正下界 >0。② P−B 校正下界 >−0.20 个百分点（小数 −0.002）。第二项是非劣检验，容忍损失约为既有 B−A 增益的 10%，不是优于 B 的证明。未过即 STOP_FIXED_AREA_AP。不得事后扩大界值。
- **实际工作点护栏**：P 对 A 的正常共同像素差逐件为 0；在 A 的冻结阈值下，类内 TP/全部阳性像素的召回差宏值 >0 且配对 95% 下界 >0；P−A 的 AUPRO .30 和 .05 以及 tiny 区域宏平均覆盖率的差各自 95% 下界 ≥−1 个百分点。未过 STOP_FIXED_AREA_OPERATING。tiny 沿用父版 <196 像素，覆盖为每个区域被报警覆盖的像素比例，类内区域平均后十类等权。不得用测试标签选择部署阈值。
- **机制门槛**：P−U 的 AP 点差 >0 且 95% 下界 >0，未过记 INCONCLUSIVE_SHIFT。全部通过才记 GO_FIXED_AREA_EXPLORATORY。按资产/恒等、主 AP、固定工作点、机制顺序裁决，完整报告所有已执行比较。Bcal 与 P 同列正常面积、召回、PRO、tiny 覆盖及区间。若简单阈值可达到同等或更优表现，必须将实用优势记为未确立，禁止宣称优于阈值校准。
- 报告全部类别和失败例。固定 A 阈值下，每件保留 K 个报警像素、L 个标注阳性像素时，任意重排最多命中 min(K,L)。另算逐视角上限之和 Σ_v min(K_v,L_v)。分别汇总 P/V 的实际 TP、可达上限、预算为零却有缺陷件数及空掩膜视角的报警转移，区分预算不足与排序错误。上限只在评价后计算，严禁输入方法。
- 对照 013 报告 50% 召回主工作点和 75/90% 敏感性下 7/14px 邻近、全部背景、正常及异常空视角 FP，固定低 FPR recall/PRO、AP 的 A7/B7/C7/D7 损失分解、tiny/small/large、单格/跨格。按标签得出的工作点仅事后诊断。按对象给出 P 相对 A 和 B 变化最大正负例，披露并列、空视角和连通域局限。

### 6. 一次性交付

- `instructions/TASK-014.md`、`reports/TASK-014-FIXED-AREA-REPORT.md`、`results/fixed_area_localization/README.md`、实现与测试、冻结配置、父版绑定、阶段 seal、阈值与来源、置换不变量、预算上限、逐件和逐类小表、主比较与区间、机制与成本、失败日志摘要、仓外 SHA、精确复算命令。提供无需 GPU 即可核对小表及主要汇总的只读验证脚本，数组和完整抽样结果仓外保存。
- 同步 README、CURRENT_TASK、ACCEPTANCE_LOG、RESEARCH_DECISIONS、RESEARCH_PROGRESS 和 reports 索引，登记 #51 独立验收及本次限制。只提交源码、配置、小表和摘要。任何停止、阻塞或负结果如实归档，禁止自动续跑新任务。提交原任务分支，创建关联本 Issue、以 #51 分支为 base 的 stacked draft PR，提供精确 head 和复核摘要后停止，等待负责人独立验收。

## 本地执行登记

- 仅在父提交 8f99a52f3a8279fb3cf076529fc07b9f796e8baa 建立独立分支。冻结文件保存源码、协议、输入及封印摘要。E0 先做合成单测与 CUDA 虚拟物件探针。E1 逐类核验源文件和 M2 重放，fit 只作分数变换回归，cal 按阈值核对并锁定 Bcal。E2、E3 每次只读取对应封印归档。读出和排序按物件，完整抽样数组保存在仓外。大分数图为内存暂存，用封印逐灯输入和固定排序精确重建。
- 两类直算复核固定 Bird、Car，权重取原样本及首次、末次重抽。Bcal 与 B 共用排序和曲线。工作点指标为像素召回、区域等权 PRO 和 tiny PRO。逐件上限与视角上限均以 A 的报警预算为准。并列统计以 B 同值且 P 跨越 A 阈值定义。运行时间以各阶段进程墙钟计，探针与 fit 共享时间限额。
- WSL2 在仓库根目录运行以下入口。每一步确认输出和独立提交阶段封印后才能继续。每阶段输出目录排他创建。停止时保留失败日志和既有文件。

```bash
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
PY=/home/xinnan/.local/venvs/vicad-task-002-stage2/bin/python
undefined
$PY -B -m tools.attribution.fixed_area freeze
# Commit the protocol, code, tests and freeze.json.
$PY -B -u -m tools.attribution.fixed_area probe
# Commit the probe seal.
$PY -B -u -m tools.attribution.fixed_area fit
# Commit the fit seal.
$PY -B -u -m tools.attribution.fixed_area calibration
# Commit the calibration seal.
$PY -B -u -m tools.attribution.fixed_area development
# Commit the development seal.
$PY -B -u -m tools.attribution.fixed_area test
```
