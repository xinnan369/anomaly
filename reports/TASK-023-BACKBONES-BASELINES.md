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
