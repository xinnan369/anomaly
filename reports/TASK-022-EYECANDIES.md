# TASK-022 · Eyecandies 六光照迁移：代码已冻结，实测被资产门阻断

**判定：BLOCKED_ASSET；两个科学问题均 INCONCLUSIVE。** 这是同一视角六种 RGB 观测、以目标域正常样本建库的合成域迁移实验，不是零样本或真实工业独立确认。当前没有证据说 C12 优于 B12、非劣于 B24 或推理更快。保留 P；没有改动 TASK-021、兄弟任务、历史封印或基线。

| 子问题 | 已交付/实际覆盖 | 未完成、不可结论的部分 |
|---|---|---|
| 数据来源与隔离 | 作者的十个类别入口、四个官方划分、六种照明的意义和评分成员表；按单件绑定的清单与显式禁读规则 | 已核实十个 TAR 的官方页面大小字段；未核实数据许可、完整资产、逐包可信 SHA 与最终传输端点。此轮真实图像、标签、掩膜读取 **0** |
| 参考/正常风险 | 180/500/500 件参考、校准、开发的唯一索引规则与外部冻结回执代码 | 处理 **0/180、0/500、0/500**。无真实配对、gamma、阈值、报警面积或正常资源探针 |
| 配对机制 | 15 个匹配、8 个固定配对方向、20 个平衡方向；直接求和与二次型的合成核对 | 无目标域期望 Q；数学恒等式不是定位收益 |
| 公开评价 | 分离预测/评分、每类防重写检查点、每件 34 图与 24 切片封存、后验只读审计、类内整件配对 10,000 次 | **0/10 类，0/500 件**；C12−B12 和 C12−B24 的点估计、95%/97.5% 区间及符号数均未定义；没有负结果，也未消耗一次性测试 |
| 误差、背景及开销 | F24、实际 MSE 比、AUPRO、tiny、固定阈值 TP/FP、近邻 FPR、方向分布及工程成本分开输出 | 所有真实 AP/区域/误差/误报/时延项未测；未传输任何数据、权重或依赖。私测未访问、未提交 |

## 来源、既往暴露与资产审批

[原论文（Bonfiglioli et al., ACCV 2022）](https://openaccess.thecvf.com/content/ACCV2022/papers/Bonfiglioli_The_Eyecandies_Dataset_for_Unsupervised_Multimodal_Anomaly_Detection_and_Localization_ACCV_2022_paper.pdf)、[作者项目](https://eyecan-ai.github.io/eyecandies/)、[官方分割/格式](https://eyecan-ai.github.io/eyecandies/download)、[分类包目录](https://raw.githubusercontent.com/eyecan-ai/eyecandies/main/docs/download.md)。image_0 全聚光；1 下、2 右、3 上、4 左、5 全局光。一次观测序列仅代表一个物件。每类官方 train=1000 正常、val=100 正常、test_public 预计 25 正常+25 异常；private 排除。官方[转换定义](https://github.com/eyecan-ai/eyecandies/blob/main/dags/to_anomalib.yaml)使用 `metadata.anomalous`；不以掩膜是否非空推导官方物件标签。示例代码仓库的 [GPL-3.0-or-later](https://github.com/eyecan-ai/eyecandies/blob/main/LICENSE) 不证明数据包本身的许可。完整版本、数据使用权及来源须通过可信记录核实；未经核可不转载数据。

[008B 项目资产清点](TASK-008B-FEASIBILITY-REPORT.md)和 [009A 外部数据清单](TASK-009A-AP-DIAGNOSIS-REPORT.md)显示过去只记录了可行性，未找到这批归档。此次复查原机已登记的项目/数据/下载父目录的**直接条目**与云端常用目录，没有可识别的 Eyecandies/eyecan 缓存。不是全机递归搜查、更不能据此证明研究人员此前均未见公开标签。须保留暴露来源记录；不宣称已完成独立确认。

**所需审批/缓存一次列明。** 最省事的是提供已有合规数据根、版本、使用许可、逐类完整性及提取回执。否则，十个文件对应的作者 Drive 入口见[逐项资源清单](../results/eyecandies_transfer/resources.json)。原文/官方格式页未给出可核的完整逐包字节及 SHA-256，最终跳转、国内镜像和展开大小也未核。不能用第三方重打包体积代替。需先补足逐文件来源和最终端点、预期准确字节/总预算、目的地、版本、可信 SHA-256/适用 CRC、许可和直连物理网卡。按[下载规则](../tools/DOWNLOADS.md)：未知大小先报，单件或累计超过 1,000,000,000 B 须提前授权，境外入口/重定向另行明确例外；Windows 原生受控入口使用负责人独立签名及账本。未经许可不做 HEAD/Range/重定向探测、不拆包绕限、不自动找替代镜像。此段记录初始冻结；当前受控入口可执行预算/实际载荷均 0 B。详见文末补充。权重和上游源优先复用已核实的既有离线副本，无需 M²AD 测试资产或第二骨干。

原始有效载荷估算：十类 FP16 四相位参考库 6,584,094,720 B；500 件封存的预测、单灯切片、FP64 F24 和原始 O 平均约 3,477,520,000 B；合计 10,061,614,720 B（约 9.37 GiB），不计原始数据、封装、模型、评分工作区。执行前预留 1.25 倍加 2 GiB（约 13.72 GiB）**另加**原始包/解压目录与环境。单类流式保存在独立仓外目录。这是尺寸推算，不是 GPU/内存实测；真实时间、显存、RSS 只有正常探针通过后才有数据。

## 实现与实证边界

[Issue 快照](../instructions/TASK-022.md) · [完整冻结手册/命令](../results/eyecandies_transfer/PROTOCOL.md) · [分割及指标配置](../results/eyecandies_transfer/config.json) · [清单与曝光约束](../results/eyecandies_transfer/manifest-rules.json) · [阶段状态](../results/eyecandies_transfer/status.json)。

- 预登记及实现提交 `7bb7b45beeed80689a6a74751a0d9d2b4564d903`，直接父提交为 `b8913c5bb90ddf9ed7316e0b21284f7ec98eebe9`。独立分支 `research/task-022-eyecandies`，PR base `research/task-020-pairing-attribution`。[冻结链](../results/eyecandies_transfer/freeze.json)记录的是**代码**而非正常数据回执。真实正常回执尚无，预测实际阻塞。
- [36 个合成/隔离测试](../tests/task022)全部通过。覆盖同分与字典序、常量/翻转/独灯、错序与非有限值、只读取所选切片、分离 PRNG、014 精度顺序、50 项 higher 阈值和严格报警、逐件重抽、近邻并列阈值、tiny 严格边界及缩放消失、重复身份/错灯/断点/标签隔离。另一个[独立审计](../tools/task022/audit.py)从节点平均和分数阈值直接重算：最大 Q 残差 2.082e−17，配对/平衡平均残差 0；600 个合成加权 AP 重算最大误差 2.221e−16。它们只说明这些数值/隔离逻辑通过了所列案例。
- Linux CPU 合成执行的精确包版本、命令、测试数及资源标记见[复跑证据](../results/eyecandies_transfer/evidence.json)。云端没有 torch、torchvision、ADEval 或可用 CUDA。本次没有在真实数据上运行 B/14 GPU 和 ADEval 路径，不能主张完整入口已在目标机器验证，亦无实测时延可归于本任务。未为本任务占用其他计时设备。
- 完整工作的曝光条件：先在核验缓存上用纯正常数据完成拟合、校准/开发和资源探针，提交正常回执。后续只评冻结的 500 件公开队列一次；类间身份、6 灯齐全、掩膜并集、缩放消失、错误/空掩膜完整保留。缺项不得换类、换孔径、重开历史 E3 或覆盖失败。

## 图表

![六观测处理示意](../results/eyecandies_transfer/figures/01-six-observations.svg)
![十类的两个主对照；无真实观测即不绘点和区间](../results/eyecandies_transfer/figures/02-class-effects.svg)
![预定编码次数与未测的误差比](../results/eyecandies_transfer/figures/03-budget-and-error.svg)

提交十类缺失表及[SHA-256 清单](../results/eyecandies_transfer/bundle.json)，待独立验收；不自合并。

## 负责人授权后的官方元数据复核（不读数据集载荷）

[逐包官方来源、预估上限与就绪条件](../results/eyecandies_transfer/asset-metadata.json)。负责人已允许本任务的必要操作及官方境外来源；**本项不是再次索取同一项授权**。十个作者链接全部返回预期的 `.tar` 文件名及 `application/x-tar`，Drive viewer 的文件大小字段合计 **27,185,786,880 B（25.32 GiB）**，不是 HTTP 确认页大小。八个 HEAD 到达 Google HTML 确认页，另两个 HEAD 超时；不能据此声称最终二进制路径和散列已核。未向归档发起实体 GET，没有访问其中任何样本。作者下载代码确认十个 ID，但没有列可信 SHA-256；其无长度时的 2³² 不能作预算。项目鼓励研究使用及引用，不因此把代码 GPL 套给数据。

拟定硬上限为上述十个文件**一份**合计 27,185,786,880 B，不含重试/其他资源。核对受控下载器后修正：组装完整 TAR 后仍保留全部分块，若选择性展开总量不超过归档，默认无清理路径需 **89.67 GiB**（分块＋归档＋展开＋实验预留），建议先核实本机独立 **100 GiB** 空闲。64.35 GiB/70 GiB 仅适用于已有核验的单份归档、不留传输分块的路径。当前云端空间少于原档总量。仍缺可信逐包 SHA-256、数据使用权与版本凭据、最终二进制物理直连路由以及仓库规定的负责人独立签名 Windows 精确计划；不伪造签名，不下载无完整验证链的文件。接受已有合规 cache 可免下载。真实实验规模 180 参考（17 件留一）+500 校准+500 开发+500 公测，共 40,320 次 448 图编码；其中公测 12,000 次。首类正常探针未跑，不能可靠承诺小时数。科学结论和一次性测试状态不变。

## 采购交接补充

[不可执行的十包草案](../results/eyecandies_transfer/download-plan.draft.json) · [签名前核验与磁盘修正](../results/eyecandies_transfer/ACQUISITION.md)。源码核实不允许先取未知文件再倒填 SHA；Google 带查询的入口和 HTML 确认页不等于可签的二进制 Range 源。已核作者公开论文、发布页、代码许可、正式软件 Release 和既有下载问题；无公开可核的独立数据使用条件、数据修订与十包可信摘要。未替负责人签名，未对外联系，未新增数据传输或实验。

2026-12-24 续查：[十包已在本机、正常队列目录预演](TASK-022-CPU-PREPARATION.md)；[RTX 3090 合成 CUDA 联调与来源核验](TASK-022-LOCAL-CUDA-PREFLIGHT.md)。真实冻结未启动；公开测试仍为 0/500。此前“零传输/未实跑 CUDA”描述相应早期阶段。

2026-12-25：[十类正常阶段来源受限预备执行及复核](TASK-022-PREPARATORY-NORMAL-RESULTS.md)已完成180/500/500。原报告及status.json描述的是正式未执行快照；新证据不等同正式正常冻结/公测授权。

2026-12-25 续查：[合成正式评分边界和正常工件交接审计](TASK-022-FORMAL-BOUNDARY-HANDOFF-AUDIT.md)完成；原冻结实现未改、正式正常回执缺失、公开0/500。

2026-12-25 续查：[正式唯一评价及独立复核](TASK-022-FORMAL-EYECANDIES-RESULTS.md)。本早期status.json为历史未测快照，当前真实结果见正式报告/score-summary。
