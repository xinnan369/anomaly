# TASK-025B · 独立真实多光照工业数据调研

**结论：有适合外部探索的实物数据，没有据此完成外部实验，更没有验证低误报部署。** 首选 CSEM-MISD 的齿轮、螺钉：固定相机下同一工件有 108 次真实单灯曝光，且有人工像素掩膜。每类官方测试集只含 19 个正常工件；即使 0 个误报，真实逐件误报率的单侧 95% 精确上界仍为 **14.59%**。不建议为了验证“1% 误报”下载整库。需要更大队列时，先核实 MV-AD2025 磁芯与贴片电感的同件四灯清单；如无法建立实物/批次身份，则改用按批次前瞻采集。[CSEM 数据与许可](https://zenodo.org/records/7410513) · [原论文 §3–4.1](https://doi.org/10.1007/s00138-021-01244-z) · [MV-AD2025 固定发布说明](https://github.com/XMVLab/MV-AD2025/blob/4f7c285e601b632e078c7d65cfb87df76b5fc0b0/README.md)

本报告对 [#77](https://github.com/xinnan369/anomaly/issues/77) 中的 **025B 调研与设计** 负责，不使用 025A 的结果来选库或调设计。2026-12-27（北京时间）只阅读公开论文、作者项目页、数据发行页及已固定仓库文档；数据、权重、依赖下载 **0 字节**，未申请账号、接受数据条款或联系作者；没有训练、推理、开测、调用私测服务器或写论文。以下参数、预算和样本量均为未来方案，不是运行结果。

## 核实了哪些候选

[候选矩阵](../results/task025/b/candidate-matrix.tsv) 逐一给出实物、配对、灯号/配准、分母、分割标注、批次、分辨率、分发与成本；[一手来源及文内证据位置](../results/task025/b/primary-sources.tsv) 和[检索记录](../results/task025/b/search-log.md) 可逐条追查。分级以**完整真实 025C 验证**为标准：**直接可用 0、需核实或适配 5、排除 6**。零不表示公开世界不存在合适数据，亦不表示候选无科研价值。公开标签存在不等于本团队已经看过或从未看过；历史暴露必须独立登记。

|候选与层次|最能决定取舍的证据|
|---|---|
|**首选 CSEM-MISD**，适配|物件静止，9 层×12 方位，独立单灯图、灯矢量和强度均有定义。每类齿轮/螺钉共 35 正常与 35 缺陷；各原训练 16+16、测试 19+19。垫圈 70 个全有缺陷，不能作该类正常训练或误报验证；几百个未标记件也不能擅作正常。生产批次未公开证明独立，灰度、样本量及薄划痕缩放须明列。[数据](https://zenodo.org/records/7410513) · [论文](https://doi.org/10.1007/s00138-021-01244-z)|
|**备选 MV-AD2025**，待验|磁芯采集组合标为 2 面×4 光源，贴片电感标为 4 面×4 光源，含 Good/NG、像素掩膜说明，但其数量表不能反推出四灯齐套的独立实物数。仅在清单证明同一工件同一面四原帧、批次和标注可关联时采用。电容只有 3 源、瓷砖只有 1 源，不作代理。[发布说明](https://github.com/XMVLab/MV-AD2025/blob/4f7c285e601b632e078c7d65cfb87df76b5fc0b0/README.md)|
|MSDD，待适配|论文明确区分真实多角照明原图与混色图；六相机不是六灯。1507 个有缺陷铸件上的 15% 重叠裁块、背景块和 VOC 框，不能产生正常整件分母或像素边界。[原文 Methods / Data Records](https://pmc.ncbi.nlm.nih.gov/articles/PMC11830798/)|
|Real-IAD D³，待验|有单相机四区光度立体采集装置；发布说明展示 RGB／伪 3D／点云，不证明可取得独立四灯原片。不能用法线反算输入。门控全库显示 278 GB，未申请。[项目](https://realiad4ad.github.io/Real-IAD_D3/) · [发行卡](https://huggingface.co/datasets/Real-IAD/Real-IAD_D3)|
|Fu 等的 USB 连接器，待适配|固定工件，左/右/上/下是真灯；作者报告批次留出。表内 3600/900 是正常**裁块**，没有足够的整件正常和像素轮廓证据。[论文 §2 / Table 1](https://ris.utwente.nl/ws/files/278719723/10.1016_j.ymssp.2022.109109.pdf)|
|MSC-AD、MVTec AD 2，排除本协议|前者是 3 档光照×4 分辨率。后者公测确有固定场景的多光况及标注，但光况包含曝光或组合灯，常规训练正常件并非完整逐灯参考，不能拿测试正常件补。[MSC-AD](https://msc-ad.github.io/MSC-AD2023/) · [MVTec 论文 §3.2–3.5](https://doi.org/10.1007/s11263-026-02743-0)|
|Real-IAD、RobustAD，排除本协议|前者五个相机视角；后者研究灯光、姿态及背景域变换；两者均未证目标所需的同视角独立灯栈。[Real-IAD](https://realiad4ad.github.io/Real-IAD/) · [RobustAD](https://huggingface.co/datasets/AmazonScience/RobustAD)|
|M²AD、Eyecandies，排除独立真实验证|M²AD 就是本项目已见来源，换发行镜像仍重复；六种光照的 Eyecandies 是程序化合成，已有 #72，不是另一套真实工业数据。[M²AD](https://doi.org/10.1016/j.patcog.2026.113666) · [Eyecandies](https://eyecan-ai.github.io/eyecandies/)|

## 为什么先选两类，而不先下载大库

CSEM v0.2.0 的公开数据许可为 CC BY-NC-ND 4.0；Zenodo 显示 gear 6.8 GB、screw 6.6 GB、washer 888.1 MB，全套 14.2 GB（页面各值已舍入）。如未来批准，只考虑前两包，约 **13.4 GB**；全灯源强由已发布元数据定义，可以先冻结单个中等仰角、等方位的六灯子设计，而不是看见异常后选灯。原图、裁块、派生图版不对外上传。公开链接和许可不自动满足本仓库国内镜像、端点、路线和审批要求。[官方版本、Files / Rights](https://zenodo.org/records/7410513)

两类各 19 个正常件也意味着经验 FPR 最小非零步长为 **5.26 个百分点**。因此 1% 与 5% 上限都只容许 0 个误报；每类 19 个异常件若要求达到 95% 经验召回，也必须全检出（18/19 不到 95%）。这些是分母造成的限制，不是模型性能。将两个正常组凑成 38 件，零误报上界仍约 7.58%，且总体界不能保证任一单类或新批次。仅为探索时，可做类别等权 Pixel AP、完整平均的误差比，并如实显示工件级曲线；真正的低误报声明需另行扩容和独立阈值校准。

## 可执行的后续方案，现不执行

- [025C 首选/备选方案](../results/task025/b/transfer-protocol.md)：冻结物件/批次划分、亮灯与半 patch 相位规则、相同预算和判据。保留 A/B/R/C/Full 的 L/2L/2L/2L/4L、参照 P、逐件配对区间。明确 +0.20 pp 同预算目标和 −0.20 pp 非劣界，两者不等于最优配对独立提高 AP。
- [自主采集及样本量](../results/task025/b/collection-and-power.md)：4 产品示例、4/6/8 灯物理方案、隔离批次、微缺陷双人标注和包含非零误报的设计。四类逐类同时控制单侧 95% 且欲上界 1%，即使均零误报，也需 **每类 437 个独立的正常测试件**，不是四类合计 437 个。
- [可复算算式](../results/task025/b/check-design.cjs) 与[机器可读数值](../results/task025/b/planning-arithmetic.json)：运行 `node results/task025/b/check-design.cjs`，无需安装包、读数据或联网。此次以 JavaScript V8 执行同一源码；闭式与二项分布累计递推独立核对，检查临界前一整数不能达标。检索本身无随机种子；未来预留种子见草案。
- 固定只读协议：[TASK-020 配对定义](https://github.com/xinnan369/anomaly/blob/b8913c5bb90ddf9ed7316e0b21284f7ec98eebe9/reports/TASK-020-PAIRING-ATTRIBUTION.md)、[六灯迁移定义](https://github.com/xinnan369/anomaly/blob/9042682c27b6e0fce9fdf0e72800c95d8fbc0b48/instructions/TASK-022.md)、[ViT-S/14 的固定定义](https://github.com/xinnan369/anomaly/blob/745da52a80cea4a2d1d028ea50618bdfcef188e7/instructions/TASK-023.md)。另读 [#73 双掩膜事后报告](https://github.com/xinnan369/anomaly/blob/745da52a80cea4a2d1d028ea50618bdfcef188e7/reports/TASK-023A-MASK-SENSITIVITY.md)、[#72 同快照事后补评报告](https://github.com/xinnan369/anomaly/blob/9042682c27b6e0fce9fdf0e72800c95d8fbc0b48/reports/TASK-022-POSTHOC-SNAPSHOT-RESULTS.md)、[#76 已有论文证据边界](https://github.com/xinnan369/anomaly/blob/be17f60d58e6a538face2642e3ed8cfa5f283b1e/reports/TASK-024-PAPER.md)：已见 M²AD 十灯队列、Eyecandies 合成六光况和不同骨干/掩膜的事后结果彼此分立，不能充当本次外部效果证据。

**状态：025B 调研和方案完成；批次独立性、实体清单、合规取得数据和统计精度尚不全，025C/025D 未开始。** 不对公开候选的端点可达性、个人直连、解包空间或实际校验作未经验证的承诺，不将阴性或无从判断的候选隐去。
