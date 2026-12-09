# TASK-007A3 · 真实缺陷泛化 P0/P1 预查

负责人此次授权本地资产审计及协议准备，P2 待单独授权。精确父提交 `b9262f55e2f37a7da1c1038cbdad08bd1a996311`。TASK-007A2 文档收尾 ACCEPTED，研究交付维持 ACCEPTED_WITH_EXCEPTION。完整协方差、固定循环与 P7 跳层核心主张维持停止。Top2 和 P10 仍是待验证的候选或对照。[本轮授权](https://github.com/xinnan369/anomaly/issues/17) · [A2 收尾验收](https://github.com/xinnan369/anomaly/pull/16#pullrequestreview-6259879335)

## P0 物件、数据范围与独立性

固定发布 `05abc5d03167354a7ef98541236b5c0bd00abadf` 的 M²AD 清单实有十类。共 998 件，其中官方正常训练 299、正常测试 200、异常测试 499，合计 119,760 张图。每件占 12 视角 × 10 灯，视角 000–330 步长 30，灯 01–10。Dice 有 29 个训练物件，Holder 有 49 个异常测试物件。以类别、发布物件目录和正常／异常标签绑定物件。逐类别的训练与测试物件完整身份及类别内短 ID 无交叉。有 8 个短 ID 跨类别及训练／测试复用，禁止仅用短 ID 连接数据。

十类官方测试数据已被正式评价或诊断。正常训练物件的 180 fit、60 校准和 59 开发构成完备、不交叉的划分，剩余为 0，其中校准物件在其他任务中曾用于官方正常训练。它们只对拟议 P10 的正常拟合和阈值校准构成阶段内隔离。账本分别记录 TASK-001 至 A2 的已知用途，标明 TASK-006A 掩膜诊断、真实评价和合成干预的差别。范围为登记协议及可追溯产物，协议之外的临时访问无法判定。

只检查 VICAD-Syn 已知输入位置。在迁移的四类目录中，清单 SHA-256 相同，抽查四类各三份 RGB 字节一致。迁移目录归入同一发布的副本，未全字节复验。Car 整改样本目录只有历史 fit/probe 产物。其他任务数据未进入本轮。没有可证明有独立身份、可合法访问且此前未用于开发或评价的工业物件，结论为 **BLOCKED_INDEPENDENT_CONFIRMATION**。已见集合可以在另行批准后做一次冻结探索性评价，无法作独立泛化证据。[正常物件与用途](../results/generalization_audit/object-history.csv) · [本地范围](../results/generalization_audit/local-scope.json)

## 子类别及可见性边界

本地固定发布清单、源码生成器和既有归档清单未提供可核验的物件级子类映射。十类映射覆盖均为 0；分组及统计量留空。论文描述双子类别的背景不能用于推断任一物件的子类。清单 `detectable` 是官方筛选字段，未用它作为物理可见性标注。逐灯掩膜复用或融合掩膜相同只能说明已有标注对应，不能判断不同光照下缺陷是否可见。[子类表](../results/generalization_audit/subclass.csv) · [既有审计](TASK-006A-REPORT.md)

## 冻结主干、缓存与运行预算

现有 DINOv2 ViT-B/14 reg4 权重 346,393,545 字节，实测 SHA-256 与配置一致；官方源码在本地固定提交 `a606aa0e1614f23dad70da26430dd66095192141`，通过跟踪文件差异检查。历史 RGB 预处理为 PIL RGB，双线性 224×224，ImageNet 三通道均值与标准差归一化。每类各抽查正常训练 RGB、正常测试 RGB、异常测试 RGB 和对应的掩膜 PNG 一份，40 个原生头部均为 1024×1024。十类 train/test 缓存查验了图像顺序 SHA-256、Block 4/8/12、256×768 patch 读出、FP16、发布及权重绑定。容量按历史清单重新检查，未重新散列全部缓存像素张量。既有正式数组查验接收清单和文件字节数，历史结果与模型身份分列。Doll 原版 Dinomaly 的数值失败仍有效；存在某次历史输出不能代替原版通过。正式权重与全部预测字节历史证据由 TASK-002/005 保留。[资产回执](../results/generalization_audit/asset-receipt.json) · [正式基线身份](TASK-002-REPORT.md) · [TASK-005 核验](../results/comprehensive_evaluation/evidence/official-verification.json)

同图同位置的归一化历史缓存可以作有方向层差的近似审计。A2 的要求是先做 FP32 差分再打包 FP16，无法从两份已作 FP16 舍入的静态读出复原其精确层差。归一化 patch 也缺少未归一化隐藏态和 CLS/register，不能复原 P7 跳层。这两条路线若获准执行，需要按冻结次序重新读出或先证明新缓存等价。

E 盘审计时约 338 GiB 可用。按每图三层 × 256 × 768 × 2 字节估算，十类 train/test 全量历史式缓存约 141.3 GB，最大类别一轮约 14.2 GB，额外层差另计。每个方法的全十类 8,388 张融合视角图，若 float32 持久化 224×224，约 1.68 GB。27 条路径/灯聚合最多约 45.5 GB，另需固定掩膜及统计临时空间。按类流式复用特征与掩膜，建议不同时写全量逐灯或全部灯数敏感性数组。既往 3090 的十图 P4/P7/共享计时约 42.7/54.0/84.1 ms，119,760 帧线性外推的纯路径＋评分输入约 8.5/10.8/16.8 分钟。完整读取、哈希、拟合与整物件重采样额外耗时未测，以上不作运行承诺。P0 未启动设备探针或模型。[历史成本](../results/path_fusion/costs.csv)

## P1 协议与进入 P2 前的条件

P10/Top2 的两项主比较为 P10/Mean 和 P4/Top2。保留同外观消融、原始静态与历史方法弥补归因。真实 Pixel AP 是同一 224×224 真实掩膜和融合视角上的类汇总指标，证据口径与早期合成 patch ROI AP 不同。两项主比较各按 10,000 次整物件配对重采样及 Bonferroni 97.5% 区间判定，固定阈值后再一次性读测试。P1 只冻结方案及样本账本。精确像素同分组加权、ADEval 曲线和低误报区间尚待 P2 另行授权后实现及玩具回归。小样本下，无法可靠复算的指标或区间须留空并报告门槛不可判定。[冻结协议](../instructions/TASK-007A3.md) · [配置](../results/generalization_audit/frozen.json) · [正常对照场景](../results/generalization_audit/normal-control-cases.csv)

独立确认要求预先取得合法数据来源、稳定物件身份、历史无使用证明及独立正常校准。已见集合的备选权限需单独明确，且选型或阈值冻结后不得回流信息。A2 的已验收成果维持原样。

## P0 文件覆盖、重复与既有掩膜绑定

以固定集合的目录路径与文件长度核对各类 RGB、掩膜和分割辅助文件。首轮使用全文件 SHA-256，完成 Bird 后因磁盘读耗时停在已写回执边界，保留首轮证据。生产审计按全十类文件大小和固定的头／中／尾片段取指纹，再将所有碰撞候选做全文件 SHA-256。相同字节文件具有相同尺寸和片段，因此可以筛查全局完全重复。掩膜和非 RGB 全量 SHA-256。没有对所有 RGB 重算完整 SHA-256。重压缩或不同拍摄可能仍属于同一实物，完全重复筛查无法排除。

| 类别 | 训练正常件 | 测试正常件 | 测试异常件 | RGB 文件 | 掩膜 PNG | 已核对融合视角 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Bird | 30 | 20 | 50 | 12000 | 455 | 840 |
| Car | 30 | 20 | 50 | 12000 | 485 | 840 |
| Cube | 30 | 20 | 50 | 12000 | 553 | 840 |
| Dice | 29 | 20 | 50 | 11880 | 449 | 840 |
| Doll | 30 | 20 | 50 | 12000 | 501 | 840 |
| Holder | 30 | 20 | 49 | 11880 | 477 | 828 |
| Motor | 30 | 20 | 50 | 12000 | 600 | 840 |
| Ring | 30 | 20 | 50 | 12000 | 548 | 840 |
| Teapot | 30 | 20 | 50 | 12000 | 507 | 840 |
| Tube | 30 | 20 | 50 | 12000 | 505 | 840 |

复核 129,920 份文件，RGB 为 119,760，掩膜 PNG 为 5,080。缺失／额外／空文件为 0/0/0。全十类完全相同的 RGB 文件组为 0。同类别跨物件共享的 RGB 文件哈希组为 0，相同完整 RGB 文件多重集的物件组为 0。[覆盖与重复汇总](../results/generalization_audit/coverage.csv)

固定源代码按图像级异常标签选择原始掩膜，读取后先二值化，PIL 双线性缩至 224×224，保留缩放后为 255 的像素。正常图像是零掩膜。CPU 对每类既有 INP-Former seed 42 的 83,880 条原始掩膜、8,388 个融合视角的并集以及身份字段独立复核，汇总像素不一致 0，融合缺失或额外 0。仅使用存盘掩膜、原始 PNG 与身份字段，未访问预测异常分数的数值，也未调用评估器。按身份、视角、标签与掩膜哈希的多重集对照，以防顺序或显示名复用造成错误。[掩膜回执](../results/generalization_audit/mask-binding.json)

## 命令、环境与停止状态

原始资产审计通过 Windows Python 3.13（NumPy 2.3.5、Pillow 12.2.0）在 CPU 上运行。测试使用现有 WSL2 环境和离线守卫。审计无实验随机种子，P1 场景和重采样冻结 seed 42010。实验新增下载、模型训练、模型前向、特征提取、原型和阈值拟合、新真实异常评分均为零。以下为实际命令，复算请使用新的输出路径。

~~~powershell
python -B -u -m tools.attribution.generalization_inventory --manifest D:/vicad-syn/task-002-stage2/dataset/jsons/meta_unsupervised.json --initial D:/vicad-syn/task-002-stage2/dataset --bird E:/date/task-004-bird --holdout E:/date/task-004-holdout --output E:/date/task-007a3/inventory --workers 6
python -B -u -m tools.attribution.generalization_inventory --manifest D:/vicad-syn/task-002-stage2/dataset/jsons/meta_unsupervised.json --initial D:/vicad-syn/task-002-stage2/dataset --bird E:/date/task-004-bird --holdout E:/date/task-004-holdout --output E:/date/task-007a3/inventory-indexed --workers 6
python -B -u -m tools.attribution.generalization_masks --manifest D:/vicad-syn/task-002-stage2/dataset/jsons/meta_unsupervised.json --initial D:/vicad-syn/task-002-stage2/dataset --bird E:/date/task-004-bird --holdout E:/date/task-004-holdout --task002 D:/vicad-syn/task-002-stage2/evaluations --task005 E:/date/task-005/official-attempts/restart-20261125-071848/evaluation --output E:/date/task-007a3/masks
python -B -m tools.attribution.generalization_history --manifest D:/vicad-syn/task-002-stage2/dataset/jsons/meta_unsupervised.json --initial D:/vicad-syn/task-002-stage2/dataset --bird E:/date/task-004-bird --holdout E:/date/task-004-holdout --stage002 D:/vicad-syn/task-002-stage2 --stage004 D:/vicad-syn/task-004 --stage005 E:/date/task-005 --stage006a E:/date/task-006a-issue8 --stage006b E:/date/task-006b-lri --output E:/date/task-007a3/history-reviewed
python -B -m tools.attribution.generalization_pack --source E:/date/task-007a3 --output results/generalization_audit
~~~

大台账、原始 ID 映射及完整审计日志保留在 E:/date/task-007a3。P0/P1 交付待独立验收，P2 保持未授权。不得合并堆叠 PR 或开始其他阶段。[外部文件哈希](../results/generalization_audit/external-hashes.json)

提交自检通过 101 项离线单元测试、Ruff、Git 差异、171 个 Markdown 相对链接、11 项发布证据与 49 项仓库外文件哈希。相对精确父提交，561 个历史非状态路径的 Git blob 一致，交付范围 26 个路径。任务分支为 codex/task-007a3-audit，依赖 PR #16/#14/#12/#10/#6。
