# 025B 检索记录及证据边界

**检索日期**：2026-12-27（北京时间）。英文及中文；优先筛选 2024–2026 的期刊/会议和作者数据说明，同时倒查真正逐灯采集的 2021–2022 年实测工业系统。范围不是以词频或引用数排序的系统综述，不能证明其他库不存在。

**操作**：在公共文献检索中使用多组独立查询，打开作者/主办方网页并查 Fig./Table/Methods、作者数据主页、版本、许可和元数据。GitHub 仅取作者说明与本项目固定协议；未下载实验数据、安装依赖、取得私有链接、提交表单或联系作者。在网页索引能读论文/记录摘录而直接打开接口失败时，交叉核对共享 DOI、官方摘要、独立作者页面；来源表标为 indexed，不将“索引命中”当文件验证。未核字段显式标注。ScienceDB 10794 的 DOI 可在论文中定位，但本次没有从登记页独立取得字节数/许可；不使用第三方目录给的数字补空。MV-AD2025 使用作者 README 的固定 SHA，不拿示例性能或占位 citation 当发表论文。

### 查询记录（逐字检索式与标明的主题词组）

- `industrial surface defect dataset photometric stereo publicly available raw multi illumination raw light images segmentation same sample defect masks`
- `Real-IAD D3 dataset photometric stereo raw light images 3D lighting direction multiple images Industrial anomaly detection dataset`
- `multi illumination surface defects dataset raw individual light images photometric stereo industrial inspection public dataset dataset segmentation light directions defect multi light`；另补下列针对性精查。
- `多光源 光度立体 工业 缺陷 检测 公开数据集 多光照`（主题词组）；实际组合查询还包括 `多光照 工业 缺陷 数据集 同一工件 光度立体 表面缺陷 数据集 正常 多光源 缺陷 mask MVTec LOCO MultiLight Chinese 务 MVIP MVTEC AD2 MvTec lighting sdd`。
- `site:zenodo.org/records/7410513 screw.tar.gz washer.tar.gz GB MB MD5 6.8 GB Creative Commons Attribution`，并核对 Honzátko 等的 §3/Fig. 3、§4.1。
- `"MV-AD2025" multi-light InduDefect same sample ID dataset Chinese ID defect multi-light magnetic core chip inductor XMVLab article MV-AD multi view illumination`
- `Scientific Data metal surface defects dataset 138585 9239 single-channel photometric stereo figure data availability Data Descriptor metal surface defect dataset MSDD zenodo figshare`
- `"Fusion of multi-light source illuminated images" classification size of defective patches each direction training dataset sample numbers Normal and Deformation size camera 5 categories`
- `site:link.springer.com/article/10.1007/s11263-026-02743-0 all illumination conditions per scene "provided" public same scene only one different conditions access test all four illuminations raw images regular light setup selection shifted`
- `"Robust AD" industrial anomaly detection different light conditions same object fixed illumination lighting levels multi viewpoint train diffusion image light normal dataset available masks true official`
- `Real-IAD real world multi-view dataset per object five cameras multiple views normal defects CC BY NC SA dataset 1024x1024 GB official CVPR 2024 Real-IAD dataset number 30 150k`
- 另按 M²AD、Eyecandies 的作者出版页、官方格式和既有归档回查排重；检索论文所列数据 DOI，并比较数据卡 License 与官网网页/源代码的不同权利对象。

### 决策与复查

1. 分清五个键：产品、实物、相机/视角、灯/灯组、软件相位。只有真实同件同机位的多灯**独立观测帧**才等价于本研究输入；融合后法线、伪色和诸视角不计数。灯组/曝光清楚时可另研究，但不得冒称单灯。
2. 文件、裁块、场景、观察视图与完整工件分别计量；样本表不具备实体 ID 就不倒推。公开论文有冲突时保留原口径。例如 Fu 文中 USB 总计与分项不一致；MSDD 摘要与贡献段图数不同；MV-AD2025 四列计数没有提供完整的物件×面×灯交叉表。
3. 判定标准是“可按冻结协议验证独立实物和低误报”，不是“有官网下载按钮”。同一候选可以对定位探索有用却不足以支持低 FPR。公开支持先导不等于本任务已取得数据或已被授权运行 025C。
4. [矩阵](candidate-matrix.tsv)：11 个独立命名的候选/对照（不把 v0.1/v0.2、镜像、CSEM 的三个子类重复计数）。[来源表](primary-sources.tsv)：22 个链接登记项；其中 S05 是由原论文明确给出的数据 DOI，内容未独立打开，不作为授权/体积证据。核心候选网页元数据可复核，不代表压缩包内部已验。
5. 未查询/保存任何私有实物身份、原图、实验预测或掩膜；只提交公开来源引证和匿名聚合规划。无下载作业、运行成本测量或外部实验结果。后续如自行获得新证据，保留版本及差异，封存于新任务而非改写此审计。
