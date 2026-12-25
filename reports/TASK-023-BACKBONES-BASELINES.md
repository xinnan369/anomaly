# TASK-023 · 互补采样的跨骨干检验与主流方法对照

**结论：PARTIAL / BLOCKED_ASSETS。** 允许发表的证据仍只有 ViT-B/14 reg4 在**已见** M²AD 发布队列上的结果。本轮没有 ViT-S/14 reg4 真实编码、正常阶段、预测或评分，不能声称跨骨干有效，更不是独立数据集验证。原版 INP-Former 十类、原版 Dinomaly 九类的同口径历史分数可复核；另两项基线没有真实结果。保留 P。[逐项状态](../results/backbones_baselines/stage-status.json) · [Issue 与约束快照](../instructions/TASK-023.md)

## 1. 已知：B 骨干的成绩以及它们不证明什么

本轮基于冻结 Git 小表，未再次对 B 的评价图或掩膜评分。逐类核出 **699 件（正常 200、异常 499）、8,388 视角、88,383 正像素、5,681 个区域、5,645 个 tiny**。确认 120 组 M234 灯表、100 项历史回归，以及 009A 中 INP 十类 AP 的独立数值一致。分数为各类先合并像素计算 AP，再十类等权；不是把十类图全部混算。[人群与分母](../results/backbones_baselines/archive/cohort.csv) · [独立审计](../results/backbones_baselines/archive/checks.json)

|查询预算/视角|方法|B 骨干 Pixel AP（%）|S 骨干|
|---:|---|---:|---|
|10|A|13.57390|NA|
|20|B，冻结 M234|15.59786|NA|
|20|P，固定 A 面积的整件重排|15.76569|NA|
|20|随机互补 R20|15.91834|NA|
|20|正常 fit 最优互补 C20|15.92735|NA|
|40|完整采样 B40|15.92695|NA|

|历史同件对照|AP 点差，pp|普通 95% 区间|解释|
|---|---:|---|---|
|C20 − B|+0.32948|[+0.22002,+0.48103]|8/10 类正向，Cube −0.02678、Holder −0.02068；删一类后的点差仍为 +0.22837 至 +0.36906。|
|C20 − B40|+0.00039|[−0.03634,+0.03880]|历史六比较校正下界 −0.04789 pp 高于 −0.20 pp；支持历史 B 非劣，不表示两个方法“相等”。|
|C20 − R20|+0.00901|[−0.04250,+0.05771]|5/10 类正向；不能把选对灯带来的误差降低写成显著 AP 优势。|
|C20 − P|+0.16166|[−0.01005,+0.48155]|5/10 类正向；不更换 P。|
|P − A|+2.19178|未重建|原始核心存档另有另一套权重的 97.5% 区间 [1.94073,2.72732]；不冒充 023 区间。|

历史 019 的 C20−B **六项族内 99.1667%** 区间为 [+0.18552,+0.52687]，不是 023 的两项 Bonferroni 97.5% 区间。S 的物件重抽 seed=420232 与 B 历史 420123 不同；目前既无 S 点估计也无同身份同抽样的 B/S 联合统计，**跨骨干交互及区间未计算**。见 [逐类效应](../results/backbones_baselines/archive/ap_effect_class.csv)、[区间来源](../results/backbones_baselines/archive/ap_effect_macro.csv)、[留一](../results/backbones_baselines/archive/ap_leave_one.csv) 和 [效应图](../results/backbones_baselines/archive/backbone-effects.svg)。

**误差、误报、时间是三件事。** B 骨干 E3 的配对方向期望误差 E_C/E_R=0.75778；一次冻结分配的节点 C20/R20 MSE 比为 0.75883，224 像素比为 0.76723（普通 95% [0.76426,0.77017]）；与 B 对比的像素 MSE 比 M_C/M_B=0.15168。这些是到完整采样的逼近，不是 AP，也不是速度。固定阈值下 C20 相对 P **多 64 个 TP、407,223 个 FP**，其中多 4,734 个正常背景 FP，异常物件背景多 402,489。正常件报警数 181→178/200，正常报警连通域 4,433→3,674；较少触发的件不代表较少的误报像素。B 的固定点在主风险表使用 Bcal 而非原始 t_B。[误差图](../results/backbones_baselines/archive/backbone-errors.svg) · [逐类背景分母](../results/backbones_baselines/archive/risk_class.csv) · [50/75/90% 召回、7/14 px 邻近风险](../results/backbones_baselines/archive/near_class.csv)。本轮未测端到端时延。

## 2. 已知：两种有可比预测的原版方法

下表严格在同类别交集及共同 224 口径上比较，只是历史预测的描述性横比。网络输入大小、正常训练数量和优化方式不同，不能当作预算相同的胜负。AP、AUPRO(.30/.05) 分开，不拿图像/物件 AUROC 补 AP。

|共同支持|方法|Pixel AP %|AUPRO .30 %|AUPRO .05 %|
|---|---|---:|---:|---:|
|10 类|C20/B 骨干|15.92735|97.79726|91.41249|
|10 类|INP-Former 原版|8.92654|91.88083|69.05787|
|排除 Doll 的共同 9 类|C20/B 骨干|15.35722|98.24899|93.42842|
|同 9 类|INP-Former 原版|6.75283|92.50489|70.00377|
|同 9 类|Dinomaly 原版|5.49321|90.94603|74.73070|

Dinomaly/Doll 原版失败留 NA；其独立稳定版 Doll AP=23.52040%，绝不作为原版第十类。PatchCore 与 AnomalyDINO 0/10；4 种锁定主流方法中仅 **2 种**有原版可复核分数，不能用 M²AD 数据集名充数。原文 Synergy 下的 CDO、RD++、MSFlow 是确有定义的方法，仅列文献对照，不混入主表。[完整交集](../results/backbones_baselines/archive/common_support.csv) · [180 行覆盖矩阵](../results/backbones_baselines/archive/coverage.csv) · [文献/代码/训练差异](../results/backbones_baselines/sources.md) · [历史运行成本，不是当前速度](../results/backbones_baselines/archive/historical_cost_separate.csv)

## 3. 新实验的真正边界

- 科学与实现冻结提交：`37173f5525f5bb9803bf1966cf1b1c9630539337`；直接父为已验收 `b8913c5bb90ddf9ed7316e0b21284f7ec98eebe9`。独立分支、独立草稿 PR，base=`research/task-020-pairing-attribution`。[44 份关键文件 SHA 及三个历史源树绑定](../results/backbones_baselines/producer.json)。
- 真实 probe/fit/cal/dev/seen **均未运行**。私有原生 ViT-S/14-reg4 不在已查的本机模型缓存，已知历史 B-reg4 权重不可替代；不声称全盘无其他副本。负责人已允许本任务使用指定境外官方源。在 Windows 上只发 HEAD（不接收正文），两个 Meta 原址与 PyTorch 的官方跳转最终地址都返回 200，连接均对应物理网卡。三份权重分别为 **88,291,785 / 88,283,115 / 138,223,492 B**，合计 **314,798,392 B**。两个 Meta 文件的大小与第三方固定 LFS 指针相符，但响应都未提供官方完整 SHA-256；WR50 仅有官方文件名中的八位前缀，完整 SHA 和权重条款仍待核。Windows 未配置项目要求的独立签批公钥信任文件，未能验证逐文件签名计划，故实际下载 **0 字节**。两种新增基线均无已验证的原作者桥接，不跑替代算法。[最新逐文件 HEAD、许可边界与阻塞](../results/backbones_baselines/asset-metadata-update.json)；[冻结时的来源/依赖快照](../results/backbones_baselines/asset-plan.json)。
- 本执行环境没有 PyTorch、ADEval 或可用 CUDA 实验栈。按 S 特征维度和合法相位节点计算，本实现持久参考库 **65,840,947,200 B（61.32 GiB）**，六种方法完整 seen FP32 图 **10,101,030,912 B（9.41 GiB）**；加预留和临时空间工作盘需至少 **80.73 GiB**，不含额外的角色隔离 RGB/标注文件。云端可用约 18 GiB，不满足。真实吞吐、峰值显存和小时数目前都未知。[实读环境](../results/backbones_baselines/cloud-capability.json)。
- 若前置条件满足：先用正常样本的端到端编码/匹配探针估算资源。S 独立 18 正常/类建库，正常查询逐件 LOO；四相位分别估 gamma，不沿用 B 数值。同预算 B/P 冻结历史 M234，R20 历史平衡种子，C20 每类每视角枚举 945 个五对匹配，按 019 方向；32/252 穷举/解析回归。P 在 12 视角整件上稳定重排，保持 A 每件的全部严格阈值面积。正常校准 t_A、t_B、K 由自身原生 P99 和 224 的严格 > 重算；连通域及面积/件率风险不通过即停止。
- 所有新类别先封存 6 项预测与未取标签的机制摘要，十类齐备后才允许评分清单。新 AP 差按正常/异常整件分层、类别排序的 PCG64 子流配对重抽 10,000；主对照同时报普通 95% 与两项 97.5% 校正。同预算线为 ≥+0.20 pp、校正下界 >0 且至少 7/10 类正；非劣只看校正下界 >−0.20 pp。不得以局部样本替代 699，预测不因门控删件。仓外输出失败即留存，不为结果重开尝试。
- 65 项合成/档案测试，**64 通过，1 跳过**：缺 PyTorch 的真实 CPU gamma、匹配/留一与原插值核奇偶验证未执行；没有把替身驱动或合成图宣称为真实 GPU 验证。另有独立历史审计 68 源、19 产物、360 行近邻风险通过。S 的正式 ADEval CUDA、原生权重/LayerNorm 真实 token、正常回归以及实际跨骨干效应皆未验证。[测试日志](../results/backbones_baselines/tests.log) · [只读独立审计](../results/backbones_baselines/archive-audit.json) · [复核与解阻步骤](../results/backbones_baselines/runbook.md)。

**决策：** 历史 B 证据可以单列；S 主对照、跨骨干外推、额外基线均不得宣称成功。下一项依赖是经核对且合规的 S 权重、可绑定的角色清单、离线栈与独占资源窗口，不是调整 AP 判据或再评分 B。待独立验收；不合并、不改基线、不替其他任务宣告状态。

## 2026-12-23 本机补充：权重齐备，正常探针尚未启动

此前的“未取得权重”已由[本机离线核验回执](../results/backbones_baselines/local-s-weights-preflight.json)更新。主实验的 ViT-S/14 reg4 与 AnomalyDINO 用的无寄存器 ViT-S 长度和冻结的完整候选 SHA-256 均匹配；PatchCore 的 WR50 V1 长度和官方文件名的 SHA 前八位匹配，实测全哈希见回执，不当作官方公布的全哈希。三项合计 314,798,392 字节，由负责人提供，执行端未下载。此前跳过的 CPU 合成用例[已单独通过](../results/backbones_baselines/local-torch-cpu-supplement.json)，不等同于真实 GPU 数据验证。

原机已有 CUDA；在历史项目、模型缓存和清单位置，未确认冻结版本的干净 DINOv2 源码及带独立可信摘要的 fit、calibration、development 单角色原图清单。历史解释器也未装真实运行器要求的 psutil。历史特征库哈希不是逐帧 PNG 哈希，不能拿自建清单自证。即使有模型文件也不打开混合元数据、原图、测试标签或掩膜；正式 probe、建库、校准、开发和已见评价均未启动，未占用评价次数。两种主流基线还缺冻结口径的作者实现一致性桥接；不将权重到位记为新增模型结果。P 不变。

## TASK-023 正常冻结补记（2026-12-23）

**ViT-S/14-reg4 的正常探针、建库、校准和开发均通过；尚未做已见缺陷预测或评分。** P 保留。这次结果只支持正常风险门放行，不证明 Pixel AP、非劣、跨骨干定位收益或独立数据集泛化。

| 已冻结的正常开发门（C20 相对 P） | 实测 | 通过条件 |
|---|---:|---:|
| 八连通域总数 | 835 / 1,020，比例 0.81863 | ≤1.10 |
| 报警面积差（百分点） | +0.00850，95% 区间 [−0.00821, +0.02874] | 上界 ≤+0.10 |
| 报警件率差（百分点） | −3.33333，95% 区间 [−8.33333, 0.00000] | 上界 ≤+5.00 |

59 件正常开发品，按类等权；同件配对，类内重抽 10,000 次，seed 420122。180/60/59 个正常 fit/校准/开发身份互斥，共核对 35,880 个 RGB 槽位。另独立核对 10 个类建库文件和 480 个 FP16 银行的全部字节（含 NPY 头 65,841,008,640 B），以及 10 套校准切点与同一私有冻结件的绑定。相对历史 B 骨干，120 个类×视角中 51 个改变了灯对；按五个无序灯对与历史集合的交集计，600 对中有 190 对不同。该差异不是定位效果。

[版本化正常冻结锚点](../results/backbones_baselines/normal-freeze.json) · [独立核验与实际资源](../results/backbones_baselines/normal-gate-audit.json) · [逐类正常风险](../results/backbones_baselines/normal-development-class.csv) · [冻结前只读复核脚本](../results/backbones_baselines/audit-normal-freeze.py)。脚本只读带独立摘要的正常 job/handoff、正常回执和特征库，不读 RGB、测试清单、标签、掩膜或预测。正式独立验收尚未给出，未合并。

[仅正常数据的容量预测](../results/backbones_baselines/seen-capacity-forecast-normal-only.json)：按各类正常 RGB 字节数外推，一份完整 699 件输入约 107.53 GiB，两份约 215.06 GiB，均非实际 seen 大小；六组预测数组另需 9.41 GiB 净载荷。已见阶段及两个主流基线本次均未启动。

## TASK-023 已见阶段与主流基线：验收前最新状态（2026-12-23）

**本轮结论为部分完成：S-reg4 的正常风险三项门已通过；其 699 件已见缺陷评价受运行隔离阻断，不是科学负结果。原基线 P 保留。** 未生成新的 S 已见定位分数，不能判断相等预算 AP 收益、对 B40 非劣或跨骨干交互。以下是正常冻结提交 `b9d8dcb66140570a44ea0ccd76200cc9c78bb22e` 之后的独立保管证据；此前记录是阶段快照，未改写。

|子问题|当前可核验结果|不能推出|
|---|---|---|
|ViT-S 正常 probe / fit / calibration / development|四段 PASS。59 件正常开发中，C20/P 连通域 835/1,020，两项正常风险区间上界均过门。|缺陷 AP、AUPRO 或迁移收益。|
|ViT-S 的 699 件已见评价|角色**元数据**：8,388 视角、83,880 个唯一 RGB 哈希、120/120 历史顺序绑定、正常身份交集 0。位于正常冻结之后的两次**合成**进程隔离检查均在进入隔离 Python 之前退出；未复制真实已见 RGB，未打开标签/掩膜，真实预测/评分尝试均为 0。|容量足够不代表只读与评分隔离成立；不得把合成失败记为模型失败或把未测指标填作 0。|
|主流基线|原版 INP-Former 10/10、Dinomaly 9/10 为已有档案，未重评。PatchCore、AnomalyDINO 各 0/10 类得到新增可复核分数。|有权重、能访问作者 Git URL、合成适配测试通过，均不代表两个方法已经跑通。|

**容量不是此次阻塞原因。** 每份所需逻辑字节为 **115,286,606,569**；源端 NTFS 按 4 KiB 簇约需 115,458,060,288 B，角色端 exFAT 按 256 KiB 簇约需 127,616,942,080 B。按当时各卷空闲量另留 30 GiB 安全下限、1 GiB 元数据等（角色卷还预留其他下载空间），两侧尚有余量；这是按元数据计算的规划，不是实测复制、更不是推理计时。第一项合成检查未完成运行时绑定，第二项完成窄绑定但最终只读重挂失败。真实预测端对 RGB 不能写、对原始来源/评分材料/密钥不能读、同时可写合法输出并使用 GPU 的组合仍缺证据。停止，不再尝试，不放宽约束。

[保管方准予公开的原样回执（两次合成失败 SHA 与精确容量）](../results/backbones_baselines/seen-rgb-isolation-and-capacity.json) · [当前机器可读分项与依赖](../results/backbones_baselines/post-freeze-status.json) · [两套作者源码、官方固定下载链接及下一轮验收清单](../results/backbones_baselines/baseline-remediation.md)。作者模块、独立数值一致性和角色隔离是不同门；未经新核准整改与独立证据，不开启真实输入。草稿等待独立验收，未合并。

---

## TASK-023 终态更新（2026-12-25）：十类预测独立验收通过，原生标注来源格式门禁阻塞

**最新结论：PARTIAL / BLOCKED_LABEL_AUTHORITY_NATIVE_NONBINARY。** ViT-S/14-reg4 正常四阶段与全部十类真实已见预测已经完成、分别通过独立核验。阻塞发生于正式标签准备之前的独立原生标注物化，不是预测失败，也不是新骨干定位性能负结果。正式标签准备 0/1、评分 0/1。上述早期阶段报告是历史快照，不再代表当前预测状态。保留 P，等待最后独立验收，不合并。

### 1. 已完成：冻结正常阶段、一次科学预测及一次获准恢复

- 仍使用固定父 `b8913c5bb90ddf9ed7316e0b21284f7ec98eebe9`、科学/实现冻结 `37173f5525f5bb9803bf1966cf1b1c9630539337`、正常冻结提交 `b9d8dcb66140570a44ea0ccd76200cc9c78bb22e`，不更改方法/阈值/统计口径。正常 180 fit、60 calibration、59 development，480 个参考库合计 65,841,008,640 B 再次逐字节匹配。三项正常风险门均 PASS：C20/P 连通域 835/1,020（0.81863）；报警面积差 +0.00850 pp（95% 区间约 [−0.00821,+0.02874]）；报警件率差 −3.33333 pp（约 [−8.333,0]）。正常风险证据不能替代真实缺陷定位证据。
- 物理 E 盘断开使原唯一预测中断。依据负责人限定授权，保留原 Bird/Car/Cube/Dice/Doll 五类封存、原失败和 Holder 六个未封存数组。重新连接后独立实读全部 699 件、8,388 视角、83,880 个匿名 RGB 槽（115,286,606,569 B），不符为 0。只执行一次单独记录的恢复事件，覆盖 Holder、Motor、Ring、Teapot、Tube，没有重算旧五类。
- 两来源全部十类预测成功封存。独立十类审计与原冻结 scorer 在新版独立只读验证角色中均核对十类 class/runtime seal、诊断、精确匿名顺序、60 个完整数组的哈希/形状/类型/有限性，共 10,101,038,592 B。原科学预测尝试 1、恢复事件 1、旧五类重算 0、附加预测 0。第一次监督器后置审计失败及随后独立成功复核都保留；受限推理本身退出 0。见[原失败与恢复回执](../results/backbones_baselines/io-recovery-v1/README.md)、[十类保管审计](../results/backbones_baselines/io-recovery-v1/ten-class-audit.json)、[正式完整只读索引审计](../results/backbones_baselines/io-recovery-v1/native-sharing-v1/real-dual-projection-audit.json)。原生产输出、历史旧失败及两批来源均保持原样。

### 2. 原生共享方案与独立标注来源停止点

按照 [负责人真实标注恢复审查](https://github.com/xinnan369/anomaly/pull/73#pullrequestreview-6504378725)，原 labelprep 及原 score 冻结源不改；外置最小派生仅识别经独立声明的同类同件同视角十灯原生共享，保留原文件哈希、身份归属、Pillow NEAREST 逐灯 1024→224、布尔 OR、原总量检查和全部评分定义。冻结原回归 65/65、新共享兼容 25/25、独立等价检查 45/45、同新版实际运行配置三角色 111/111，真实双来源只读预测回执 PASS。第一轮合成中的错误中心坐标假设已保留并更正为实际已冻结 Pillow 10.4.0 浮点中心步进实测，不改变科学采样。独立 §2 签认 SHA 为 `f26c1fc164983745feb5c4dc2bd73dd97abc5e1ef5dff0bfba6bbffccc22ae40`。代码和回执[见兼容性证据](../results/backbones_baselines/io-recovery-v1/native-sharing-v1/README.md)。

独立保管及来源复核基于固定发布元数据/历史原件头部索引及已验收 RGB 角色，逐槽实核并签认元数据计划：699 件（200 正常、499 异常）、8,388 视角、83,880 槽、120 项历史顺序绑定及零正常身份交集；50,800 个十灯共享引用对应 5,080 个唯一原件，另 33,080 个显式 NoMask；计划原件总 16,969,333 B。计划阶段没有读取原掩膜像素。

**唯一真实原件物化前置尝试在首个白名单原件停止。** 该原件历史完整 SHA、字节数、单帧 PNG 签名/1024² 几何和通道检查通过，随后触发冻结原 labelprep 同等精确取值集合 `0,1,255` 的原生二值门（直接观察终端 `native nonbinary`，GuardError，外层退出 1）。原失败 JSON（SHA `edf06c0cc79412ce636770e8a14cdb428724248bbc14346cd913fba793cf433c`）持久记录零验证文件、零验证字节，不含具体 guard 文本；后者来自保管者直接终端观察而非独立复核方重读。独立停止回执 SHA `e98752db33d63160b62fb96a5224078e5362cb45aec0efca82818f377ed1070c` 再确认评分角色根为空、原/恢复/影子/global claim 八处无正式输出。已查看的第一个源失败，**其余 5,079 个未读取、状态未知**。不能断言全部原件非二值，不能断言 NEAREST/OR 后真实总量不符或历史逐像素 SHA 不符：这些真实步骤尚未执行。正式标签准备和评分尝试均为 0/1。未复制非二值源、未篡改/合成标签、未改为历史双线性口径、未重试或删样；保留全部现场。详见[独立元数据计划及真实来源失败](../results/backbones_baselines/io-recovery-v1/native-label-authority-v1/README.md)、[独立停止回执](../results/backbones_baselines/io-recovery-v1/native-label-authority-v1/independent-source-stop.json)。

### 3. 双骨干及共覆盖对照（只列历史与未评价，绝不补填）

| 方法 | 每视角查询编码预算 | ViT-B/14-reg4 历史 Pixel AP (%) | ViT-S/14-reg4 预测覆盖 | ViT-S Pixel AP / AUPRO@.30 /.05 |
|---|---:|---:|---:|---|
| A | 10 | 13.57390 | 10/10 | NA / NA / NA |
| B | 20 | 15.59786 | 10/10 | NA / NA / NA |
| P | 20 | 15.76569 | 10/10 | NA / NA / NA |
| C20 | 20 | 15.92735 | 10/10 | NA / NA / NA |
| R20 | 20 | 15.91834 | 10/10 | NA / NA / NA |
| B40 | 40 | 15.92695 | 10/10 | NA / NA / NA |

B 为同一已见发布队列的不可变历史档案，不是新评价；S 已封存预测但没有真值可评价。完整历史宏/逐类指标仍见 [冻结 B 表](../results/backbones_baselines/archive/backbone_macro.csv) 与 [逐类表](../results/backbones_baselines/archive/vitb_class.csv)。**预测覆盖不是评分覆盖**，0/60 S 方法×类别具有新分数。新增 [终态类别×方法状态矩阵](../results/backbones_baselines/io-recovery-v1/terminal-method-class-coverage.csv) 明确分别记录预测/评分覆盖。

| 主对照 | ViT-B 历史差值 (pp) | 原历史普通 95% 区间 (pp) | 原历史正向类别 | ViT-S 点差、普通95%/校正97.5%区间、裁定 |
|---|---:|---|---:|---|
| C20−B | +0.32948 | [+0.22002,+0.48103] | 8/10 | NA；同预算收益未评价 |
| C20−B40 | +0.00039 | [−0.03634,+0.03880] | 5/10 | NA；非劣未评价 |
| C20−R20 | +0.00901 | [−0.04250,+0.05771] | 5/10 | NA；配对实际 AP 收益未评价 |
| C20−P | +0.16166 | [−0.01005,+0.48155] | 5/10 | NA |
| P−A | +2.19178 | NA（历史另有不同权重区间） | 10/10 | NA |

历史 019 使用 seed 420123、六项 Bonferroni 99.1667%，不是本次 023 的 seed 420232、两项校正 97.5%。不能把旧区间当作这次的重新抽样。冻结正式 S 判据仍为 C20−B 点差 ≥+0.20 pp、校正下界 >0 且至少 7/10 类正向；C20−B40 的非劣校正下界 >−0.20 pp。**两项均 NOT_EVALUATED，不是未通过数值门**。新逐类误差、删一类、配对/方向机制、误报/报警、7/14px 风险、置信区间均 NA；跨骨干交互无配对统计，禁止相减区间端点。[历史差值和不同区间](../results/backbones_baselines/archive/ap_effect_macro.csv)与[新状态分项](../results/backbones_baselines/io-recovery-v1/terminal-contrast-status.csv)分开。

公平性表保留原版 INP-Former 十类历史 Pixel AP 8.92654%，不可同九类原版 Dinomaly 直接排名；共同九类（剔除原版失败的 Doll）原版 INP-Former 6.75283%、原版 Dinomaly 5.49321%、历史 B/C20 15.35722%；Doll 稳定版另列，不当成原版。PatchCore、AnomalyDINO 原生作者桥接缺失，均 NA，未启动或解锁。M²AD 是数据/协议，不作为额外算法。[共同类别表](../results/backbones_baselines/archive/common_support.csv)；[历史公平性来源与协议](../results/backbones_baselines/sources.md)。本轮未重新评价旧 B 或其他任务，没有新的独立数据集结论或正式部署耗时优势。

### 4. AUPRO 环境的独立限制与最终处置

冻结原 `ADEVAL_HELPERS` 中 `phase_revision.py` 目标 SHA-256 字符串仅 63 位；真实冻结 Git 对象 SHA-256 为64位，且无 CRLF。其余运行时与4个官方源码、5个帮助脚本哈希吻合。这一原固定哈希不可能通过，独立于 GPU 是否空闲。原得分器、固定摘要及帮助脚本均未改；不运行 CUDA fixture，不另选算法，不报告 ViT-S AUPRO。[原实现能力缺项](../results/backbones_baselines/io-recovery-v1/native-sharing-v1/aupro-capability-static.json)。本轮源标注停止导致所有真实 S 指标亦未评价。

**停止与交付：** 只本轮授权的、独立可核实的预测完成、元数据计划与源门禁失败，已连同原版本、差异、模拟/实际验证和摘要归档。正式标签准备、评分未执行；S 不能下结论、不调整预计 88,383/5,681/5,645 历史总量、不能用旧融合掩膜或重复读取来绕过门禁。不重启其他任务，不重新预测、拟合或训练，不删除失败或私有封存、不合并。可复核的运行入口、独立检查、公共历史档案复验和状态见[终态机器可读索引](../results/backbones_baselines/terminal-stage-status.json)及原 PR #73；任何后续源口径改变只能另行独立审查和授权，不属于本轮完成。


## 2026-12-25 · 原生灰度兼容后的唯一正式标签准备终态

**PARTIAL / BLOCKED_MASK_SEMANTICS_MISMATCH。** 上一节属于先前首件二值门停止的历史快照。依负责人委托的[独立验收补充授权](https://github.com/xinnan369/anomaly/pull/73#issuecomment-8058375155)，原生来源格式准入后来通过，但正式标签准备没有复现冻结历史掩膜，多项科学门未满足，禁止评分。ViT-S 的正常门及十类预测封存仍 PASS，不能把标签定义差异归因于模型，不是 ViT-S 的性能负结果。原 PR #73 保持草稿、不合并；保留 P。

### 1. 来源、最小兼容、单次尝试的区分

- 先前唯一源角色物化失败及其零输出停止记录保留：不同于后续获准的只读格式诊断，不能合并计数。新格式审计覆盖完整 5,080 原件、16,969,333 B，全部原生单帧 1024² 8-bit L；完整 SHA/尺寸/物理唯一/通道/身份检查通过，旧精确二值集 0/1/255 为 0/5,080 通过，所有值并集 0–255（并不意味着单张拥有 256 种值）。[独立原件审计](../results/backbones_baselines/io-recovery-v1/native-format-audit-v2/real-audit.md)。
- 独立预注册原作者 `convert('L')>0` 后仅派生原 native mode=L 且 uint8二维1024² 准入 0–255。原 v1 共享引用兼容、原冻结 37173f5 producer/scorer、通道/alpha/单帧/geometry、SHA/bytes、归属、NoMask、Pillow NEAREST、逐灯 OR、历史像素 SHA、总体量和度量完全未改。兼容派生固定 SHA **699463367330d80420b9afe4f64628acadba3ff7a973126cb07365c529715cfc**。原65、共享25、新17、原v1独立45、同配置角色123通过；旧 v1 掩膜函数逐字审查不冒称适用于新 v2，替换为双锚最小差异与新边界检查。独立源角色实物验真 5,080 个唯一文件，每原件一份原字节、无转换、50,800 槽共享，33,080 槽显式 NoMask，物理计数、校验、只读权限与身份绑定均通过。独立准入 SHA 9c28b640843e8ccd0b9db552d37922ffcaeee51fea74a337880ac63ff0a9def4。见[派生兼容](../results/backbones_baselines/io-recovery-v1/native-gray-v2/README.md)、[原字节角色](../results/backbones_baselines/io-recovery-v1/native-role-staging-v2/real-role-staging.md)。
- 保管、准备、独立输出见证角色分离。在实际固定配置和原八处全局尝试/输出不存在门通过后，独立最终准入 SHA 2bfdb55d8add24c6f705ff48de38c227db2b7cb3f70846c5309815352c43fa7e，唯一正式 labelprep global claim SHA 41113e4bcf5047cfaa2820d1f4ac976cda76cdf812e970c0280d1c32c9368c33。北京时间 14:53:02.211627 启动，15:01:23.856660 退出 1（501.645秒），不是连接中断所致，terminal SHA 5ac583237395278293f1c077343c1177b84430c4dfd8d60b6b957ecf05e8f781，stderr SHA 811cc518e273035b631022e8200423a09f3f02a4ff53c89829147ed96f23bee8，最终实际异常 `ValueError: mask semantics mismatch: frozen historical population`。proof 原字节 SHA 8d040b313ee506875edda6eeec28d21ec1d254a44772acabc55df2ff32e0a50d，直接标明 BLOCKED_MASK_SEMANTICS_MISMATCH；十类数组及 proof 均已只读封存，未生成 labels.json，raw source/identity/key 和完整数组仅留本机私有角色，未上传。
- [正式准入](../results/backbones_baselines/io-recovery-v1/native-gray-v2/formal-labelprep-admission.json) · [全局一次 claim](../results/backbones_baselines/io-recovery-v1/native-gray-v2/global-labelprep-attempt-claim.json) · [实际启动](../results/backbones_baselines/io-recovery-v1/native-gray-v2/labelprep-started.json) · [实际终态](../results/backbones_baselines/io-recovery-v1/native-gray-v2/labelprep-terminal.json) · [正式失败 proof](../results/backbones_baselines/io-recovery-v1/native-gray-v2/labelprep-proof.json)。

### 2. 同一次掩膜结果（不是模型指标）

| 预登记检查 | 冻结历史 | 唯一正式 labelprep：原 native L >0 / NEAREST / 逐灯 OR | 差异 |
|---|---:|---:|---:|
| 件数 | 699 | 699 | 0 |
| 正常/异常件 | 200/499 | 200/499 | 0 |
| 视角 | 8,388 | 8,388 | 0 |
| 正像素 | 88,383 | 282,328 | +193,945 |
| 八连通域 | 5,681 | 10,174 | +4,493 |
| tiny | 5,645 | 10,048 | +4,403 |

独立源侧先封存后对照已有正式输出；源侧和正式 proof 总体量完全一致。历史代码明确使用 BILINEAR 后 ==255，当前原冻结定义为 Pillow NEAREST、源灰度 >0、逐灯 OR；不同重采样与阈值口径本来不保证等价。当前证据不能单独量化插值与阈值各自原因，不把差异用于挑选新口径、不能修改历史总体量/原始 SHA、照抄旧融合掩膜、删样或重新标签准备。无重复科学尝试。

独立源侧见证因桌面断联延后，但在首次读取正式输出内容前独立原字节封存源侧承诺，绑定同一次正式启动、claim 与终态；不冒称在正式运算前已见证。源侧仅在独立只读角色计算既定 NEAREST/逐灯 OR，不读取实际正式输出内容，不读取 E 原件、不读取密钥、不生成掩膜文件、不打开预测、不试阈值。源侧和输出侧见证各 exit 0，指见证执行完成，不指正式实验通过。
- **8,388 视角完整性：** 两侧逐视角 SHA 再按对象/视角顺序串联为类内 SHA 链，10/10 类的链一致；每类所有 C-order bool 原像素 SHA 也一致。实测 699 件、8,388 视角，正像素与域计数完全一致于正式 proof；历史十类 C-order bool 像素 SHA **0/10** 匹配。
- 正式标签清单 labels.json 不存在，正式 opaque ID/标签顺序独立验证为 `NOT_AVAILABLE_NO_SEALED_LABEL_MANIFEST`，**不是声称此顺序已验证或实际不匹配**；证据足以否定历史掩膜等价，但不构成评分准入。
- 源侧独立承诺 SHA a7a1b18cf087747fdc91e4e26b804795074edadb3e2f2d41ad124b3dd74457ad；输出侧完整回执 SHA eeff1aa8a86dc7ce96d82eb340cd29abf400cf978c4e0ec216837d048e9d0934，[源侧](../results/backbones_baselines/io-recovery-v1/native-gray-v2/independent-source-commit.json) · [源侧终态](../results/backbones_baselines/io-recovery-v1/native-gray-v2/independent-source-terminal.json) · [实际输出独立逐类审计](../results/backbones_baselines/io-recovery-v1/native-gray-v2/independent-output-audit.json) · [输出侧终态](../results/backbones_baselines/io-recovery-v1/native-gray-v2/independent-output-terminal.json)。原独立 source witness/延迟 wrapper/output witness SHA 0124d1c0dea32135d6334e78b0cbf73d33dd3cb3f76f59b377724a3aa727c5a2 / 517d4da46622edff5e411b2a07ecc8dd99ce21d8d69f5c23e5461872cedf6022 / 40f80e6e85f88c11a1936d91a3994990141c6206df782c580f7d28b4812f5eb8；实际私有脚本不直接上传。所有聚合回执原字节发布，禁止逐件身份或哈希明细外泄。


### 3. AUPRO 环境及分项最终状态

历史63-hex摘要错误保留。依据同一审查 §3，外部 provenance 派生仅在固定 `phase_revision.py` 摘要补一字符“2”并增加完整64hex检查，其余冻结 scorer/helper/数学或官方源均不动。四官方源、六 helper、实际固定版本独立核验，唯一原 CUDA fixture 3 案例正常退出；[独立合成能力回执](../results/backbones_baselines/io-recovery-v1/aupro-provenance-v2/independent-aupro-capability-review-v2.json) SHA 8ad207826000b11e3accc2ee1a1a358016a5c9a73fddce425fb45723b2d380d7，仅 PASS_SYNTHETIC_ONLY，没有真实数据或指标，严格不替代失败标签门。既有官方 .30 非有限例维持原值。

六方法 × 十类预测仍 60/60 独立 PASS；正式评分 **0/1，0/60 指标可用**，ViT-S C20−B/C20−B40 和普通95%/校正97.5%区间、AUPRO/AP、逐类风险、跨骨干交互均 NA / NOT_EVALUATED；原版 PatchCore/AnomalyDINO 未启动，作者桥接继续阻塞。旧 B 历史共同口径及 INP-Former 10类、Dinomaly 9类档案只作为历史证据，不新评分。不宣称跨骨干泛化、定位优劣或提速。原预测成功与断盘失败保留，原一次科学预测+一次恢复、新预测0、标签准备1/1、评分0/1；不重试、不扩大授权、不启动其他任务、不清理私有现场，不合并。以[最新终态索引](../results/backbones_baselines/io-recovery-v1/native-gray-v2/latest-terminal-status.json)为本轮结果。

可复现性展示：三份独立 witness 实际源码的固定原SHA与去敏展示SHA分别登记在[代码清单](../results/backbones_baselines/io-recovery-v1/native-gray-v2/independent-witness-code-manifest.json)。展示版仅替换用户根路径并明确不可直接执行，不能冒充实际运行原字节。
