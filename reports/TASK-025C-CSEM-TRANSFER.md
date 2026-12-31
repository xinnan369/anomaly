# TASK-025C | CSEM-MISD 两类真实工业外部探索

**最终状态（2027-01-01，UTC+8）：真实外部探索执行完成，两个预设科学目标均未成立，待负责人独立验收。** 两个官方归档已完整核验，76 件全部盲预测封印后一次解盲，四项独立数值复算通过。R4 执行冻结提交为 [31ad028](https://github.com/xinnan369/anomaly/commit/31ad028f77ecf16e2fe86f92f728f5ba762ef415)；[Issue #79](https://github.com/xinnan369/anomaly/issues/79) · [草稿 PR #80](https://github.com/xinnan369/anomaly/pull/80) · [原始聚合及公开表](../results/task025c/real/README.md) · [执行回执](../results/task025c/real/verification.json)。

### 6 灯首组：预注册的唯一主分析

在一个固定视角下，齿轮和螺钉分别合并本类像素，算非插值 Pixel AP，再对两类等权平均。每类测试 19 个正常件和 19 个缺陷件；两类各 10 个正常件拟合、6 个正常件校准。B、C 每件分别为 12 次逻辑编码，Full 为 24 次。下表为 AP（%），不是相对提升百分比。

|方法|齿轮|螺钉|两类等权|
|---|---:|---:|---:|
|B|2.05567%|10.77276%|6.41422%|
|C|2.04771%|10.60201%|6.32486%|
|Full|2.07433%|10.87369%|6.47401%|

|配对比较|点差（百分点）|普通双侧 95% CI|Bonferroni 双侧 97.5% CI|正向类别|未定义抽样|预设判定|
|---|---:|---|---|---:|---:|---|
|C12−B12（优效）|−0.08936|[−0.48032, +0.07436]|[−0.57633, +0.10117]|0/2|0|未达到|
|C12−Full24（非劣）|−0.14915|[−0.49517, −0.01152]|[−0.57724, −0.00615]|0/2|0|未达到|

C 比 B 的点估计在两类均略低，未达到 +0.20 个百分点且两类均正向的优效标准。与 Full 相比，C 的点差虽然在 −0.20 以内，校正区间下界却低于 −0.20，**不能认定半数逻辑编码与完整四相位非劣**。这不意味着所有产品或照明系统上 C 必然更差。两项均按实物成对、类内正常/缺陷分层重抽 10,000 次（seed 420253），每次重新计算合并像素 AP；未用任何补充方向代替主结果。[主差](../results/task025c/real/primary.csv) · [逐类效应](../results/task025c/real/class_effects.csv)。

### 为什么更接近 Full，不一定定位更准

首组中，C 相对 Full 的节点误差分别是 R、B 的 0.9737、0.4433 倍，像素误差分别是 0.9780、0.4434 倍；正常拟合 Q(C)/Q(R) 为齿轮 0.9734、螺钉 0.9878。但同预算 C−R 的宏 AP 差为 −0.01046 个百分点，未观察到误差更小转化为定位 AP 优势。A / R / P 在首组的宏 AP 为 6.24707% / 6.33532% / 6.35549%；P 是复用 A 的分数和 B 的排名的辅助项，不是新增一次模型推理。

|灯数|规定轮转数|固定首组 C 宏 AP|各组 C 宏 AP 范围|
|---:|---:|---:|---:|
|4|3|7.694%|5.761%–7.694%|
|6|2|6.325%|6.325%–7.969%|
|8|3|7.602%|6.635%–7.602%|
|12|1|7.428%|7.428%–7.428%|

这些轮转共享实物与部分灯位，不是独立重复；预算同时随灯数变化。不能用 6 灯的另一组覆盖主结果。[全部 108 个灯组/方法/类别结果](../results/task025c/real/budget.csv) · [首组预算图](../results/task025c/real/lamp_budget.svg) · [机制表](../results/task025c/real/mechanism.csv)。

### 标注、定位和工件报警

|类别|缺陷像素，原生 / 224²|八连通区，原生 / 224²|面积 <196 像素的区域，原生 / 224²|缩放后真值全部消失的缺陷件|
|---|---:|---:|---:|---:|
|gear|17,310 / 3,285|342 / 785|323 / 785|0|
|screw|103,147 / 19,792|300 / 263|204 / 241|0|

原生每类 38×512²，评价面每类 38×224²；两个分辨率下的连通区数并不一一匹配。评价面仅含微区的缺陷件为齿轮 19、螺钉 7。未删除任何测试实物。以下定位率用各类正常 cal 的冻结像素阈值；工件 R95 另按各规则**自己的测试曲线**作描述。

|类别（C12）|AUPRO@0.30 / @0.05|命中微区数 / 总数|正常背景 / 异常件背景像素误报率|D0 / D3 的 R95 工件误报数|
|---|---:|---:|---:|---:|
|gear|0.6533 / 0.2544|189/785|0.132% / 3.997%|10/19 / 10/19|
|screw|0.3834 / 0.1402|37/241|0.444% / 2.801%|6/19 / 6/19|

AUPRO 为同分整组、八连通 PRO 曲线的精确梯形积分，不与 50-bin 算法直接对比。在各自 R95 点，两类 D0、D3 均检出 19/19 缺陷；D3−D0 的等类误报率点差为 +0.00000 个百分点，配对 95% 区间 [−2.63158, +10.52632]，不支持替换 D0。19 个正常件意味着 1 个误报已经是 5.26%；1% 和 5% 预算在本测试都只允许 0 误报，不能当作两次部署认证。即使观测到 0/19，单侧 95% 误报率上限仍约 14.59%。[工件曲线汇总与 R95 混淆数](../results/task025c/real/object_alarm.csv)；[完整聚合](../results/task025c/real/aggregate.json)另含 ≤1%/≤5% 条件下的各混淆项、同分标志、微区联合命中、未定义次数。P 和 D0 的既定角色不变。

### 证据链、实际成本与边界

- 仅采用已核验的官方 gear/screw v0.2.0 两包（合计 13,354,551,755 字节）；[版本、许可、官方 MD5 与实测 SHA-256](../results/task025c/real/source-audit.json)。每类原生训练 16 正常、16 缺陷（排除后者），测试 19+19。512² 原生人工缺陷掩膜使用由作者公开代码推导的非零支持集，最近邻到 224²。模型输入按作者单通道加载器转为亮度，再按冻结流程复制三通道。确切帧重复、漏灯、跨实物掩膜共享和角色混用均设为硬错误；无批次信息，不能据此保证独立生产批次，固定相机也不等于新的亚像素配准。曝光检查仅使用正常训练件，[24 个类别/灯位统计](../results/task025c/real/normal-intensity-audit.json)。
- R0/R1/R2/R3 的读取失败均保留在下方历史和阶段记录。R3 于 2/76 后终止，无全队列封印、无解盲、未核看这两项预测。R4 重建全部数据，三个有序清单、1,296 个输入内容哈希和整队列标签承诺一致；新跑全部 fit/cal/predict，不拼接旧预测，不按成绩调整代码。真实前 43 项 CPU + 8 项 WSL 方法测试通过。R4 的模型、阈值和输入收据绑定到预测封印，再一次向评分释放真值。评分方按独立实现重算主表、配对区间和判定，4/4 通过（容差 10⁻⁹）；这不是负责人最终验收。
- WSL2 Python 3.11.11、PyTorch 2.8.0+cu128、RTX 5070 Ti 作特征提取；保管和 CPU 评分在同机 Windows，后者 Python 3.12.7、NumPy 1.26.4、SciPy 1.13.1。真实任务不训练骨干。正常库 731,567,996 字节，拟合阶段峰值设备分配 239,593,984 字节、实际拟合计时 65.77 秒；fit/cal 共 1,536 次物理编码，另做 480 次正常缓存一致性复查；全灯全相位测试特征共 3,648 次，私有压缩预测 824,902,632 字节。整个九组共享预计算；6 灯下 C=12、Full=24 是逻辑预算，**不能推出实测两倍加速**。
- [实际命令入口与 R4 前置清单](../tools/task025c/PIPELINE.md)（正式 intake 指定 R3 盲态清单作锚，拟合/盲预测经隔离入口运行）。[冻结配置](../results/task025c/protocol.json)。未重跑旧域、未开启 025D、未修改论文、未合并。生成表图的代码见 [表](../tools/publication/render_task025c_tables.py)与[图](../tools/publication/render_task025c_budget.py)，只读已核验的聚合。[回执与阶段时间](../results/task025c/real/verification.json) · [文件 SHA-256](../results/task025c/real/SHA256SUMS)。

---

## 以下为按时间保留的历史准备与失败记录（不代表当前状态）

**原始准备状态（历史）：协议和模拟流程已交付，真实实验未出结果。** [执行指令 #79](https://github.com/xinnan369/anomaly/issues/79)、[预注册](../instructions/TASK-025C.md)、[输入规格与阈值](../results/task025c/protocol.json)、[运行入口](../tools/task025c/PIPELINE.md)、[草稿 PR #80](https://github.com/xinnan369/anomaly/pull/80)。#78 的固定父提交是 `dbbbf2ada8b6b706f3e0129a3acf259b1fff350e`。不改历史 / P 方案，不启动 025D，不合并。

## 范围与准入

- 唯一主结果为 gear+screw 两类，固定仰角5的6灯首组；其余4/8/12灯和轮转组只描述，6灯其他轮转不进入主表。方法拟合限训练正常件，阈值限校准正常件。期望每类10 fit、6 cal、38 test，各19正常/缺陷。禁以其它数据、单类或模拟替代。
- [官方记录 v0.2.0](https://zenodo.org/records/7410513) 与 [方法文章](https://doi.org/10.1007/s00138-021-01244-z)。项目负责人已就本任务批准指定两包及该境外源；只走已核验的物理直连，不回退 VPN。所属 [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/)；本地非商业科研，致谢 Honzátko 等；不公开数据、衍生图片、掩膜或逐件结果。
- gear 6,793,027,000 字节，screw 6,561,524,755 字节，合计13,354,551,755字节。公开发布 MD5 见[获取清单](../results/task025c/acquisition.json)。作者版权、官方大小和已发布校验值不等同于本地完整数据已取得。未找到能核实这两包校验值的国内实际镜像；元数据直连成功，两个命令行数据探测得到403，常规直连浏览器收到部分字节但传输不稳定。没有经本机校验的完整归档；测试图像/人工掩膜未入组、未算分。
- 已有 DINOv2 ViT-S/14-reg4 权重 SHA-256 `f433177089a681826f849f194ece3bb48f4d63fb38d32fc837e3dc7a4e5641fb`，本地源码 git `7764ea0f912e53c92e82eb78a2a1631e92725fc8`，未另外下载模型或依赖。既有 Windows Python 3.9.21 / torch 2.8.0+cu128、CPU Python 3.12.7 / NumPy 1.26.4 / SciPy 1.13.1。模型训练不在范围，真实 GPU 推理尚未进行。

## 已验证，与未验证

- 24 个合成回归用例：数据保管3，方法8，评分8，运行器5。包括 108 灯文件结构、危险归档路径/缺灯、角色与匿名 ID 分离、校验门、冻结掩膜解封、灯组预算与精确匹配、缓存/独立有限输入、边界、空掩膜、同分、AUPRO、整件配对重抽和快照篡改拒绝。测试输入不属于原始数据。
- 模拟端到端另跑两类 ×9组 ×6方法，共108条聚合，8件盲预测。每类10拟合、6校准、4测试模拟实物；使用合成距离与缩小的23²评分面，不是对真实骨干提特征的性能评估。按10,000次抽样、固定随机流复算两项主差及区间，独立程序4项复核均通过（容差 1e-9）。见[模拟回执](../results/task025c/synthetic/verification.json)、[模拟预算表](../results/task025c/synthetic/lamp_budget.csv)与[示意图](../results/task025c/synthetic/lamp_budget.svg)。不得引用该表数字说明方法在齿轮或螺钉上的效果。
- [真实指标表](../results/task025c/real/)目前只有表头，逐类/宏AP、CI、目标判定与时延均 NA，而非0或阴性实验。正式流程还要核源/全包 gzip 与 MD5+SHA、按官方计数验证、只用正常件检查缓存、拟合/校准、76件全部预测封存，最后才解封人工掩膜、以224²正式评分并独立复算。
- 失败事例：命令行无法下载、最初的模拟阶段尝试因源码中途更新被封存闸门拒绝。最终模拟在一致快照上重新完整运行；没有看到真实结论后改动。按 [PIPELINE.md](../tools/task025c/PIPELINE.md) 逐段运行 intake→fit→predict→unblind→score。正式归档与恢复映射在用户私有存储，不上传。待取得两包后继续；如实际发布版不满足实物/掩膜/灯组要求，隔离并报告，不放宽入组门槛。

### 冻结快照的本机复验（不含研究数据）

从 `9c074a7ecf487cb214c3f68e73faaff43c14840d` 独立检出的工作树复跑上述24个测试，全部通过。保留 Windows CPU 的保管、解盲和评分；真实特征提取使用同机 WSL2 的 Python 3.11.11、PyTorch 2.8.0+cu128、RTX 5070 Ti。Windows 原生的现存 Python 3.9.21 不能直接解释该版本官方骨干的类型注解，未改源码或安装依赖来绕开这个问题。

在 WSL 中，用已校验的原始权重处理一张离线生成的灰度输入，确认 O/H/V/D 四路特征形状和 GPU 分配；详见[设备验证记录](../results/task025c/synthetic/device-smoke.json)。这只说明冻结的模型能在本机新卡运行，不是对真实数据的推理或速度/精度比较。

### 数据获取状态更新（2026-12-31，UTC+8）

经发布方正式恢复访问流程后，两个官方文件均已在不使用 VPN 的物理直连上通过 1,024 字节范围读取及 gzip 签名检查，已开始按文件断点写入。此前的 HTTP 403 以及浏览器网络中断仍作为获取历史保留。镜像、分片组装和代替数据均未使用。部分字节仅证明传输已实际开始，**不计为归档完成或实验样本**。两包均需满足官方总字节数及 MD5、完整 gzip 校验并记录本地 SHA-256，才进入真实数据流程；当前独立评分仍未运行。

**2026-12-31 阶段记录（历史）：获取暂停，未开始真实实验。** 本机合法直连已证明可用但实测速率低，保留断点；按最新安排暂停源站传输。独立云端的正式下载链接普通 GET 经单次核验返回 HTTP 403，没有收到归档内容，未换出口、未启动云端中转。现有少量本机字节不能解盲、不能替代任何一个完整包。恢复所需材料仍仅为本页所列两个可核准的原始归档，或另行批准恢复已留存的本机直接下载。提交冻结协议仍是 `9c074a7`，草稿报告不作结果判定。

**2027-01-01 恢复记录（UTC+8）：** 项目负责人已明确授权恢复上述本机官方物理直连，并接受缓慢传输。重新核对两份原断点 SHA-256，两包的真实 1 KiB Range/gzip 和物理网络验证均通过。已从原断点正常续传，实测文件字节增加；不停用 VPN 服务、不用其传输归档，不重试被限制的云端。正式离线守候持续等待完整文件。真实结果仍缺测；不得使用合成回执或部分文件作研究结论。

## Pre-test amendment R1: official calibration CSV schema

Both approved archives passed the publisher MD5, gzip integrity and local SHA-256 checks. The original frozen intake stopped on the official column header before fitting, test prediction or unblinding. It produced **no real result**. Both official archives contain `x,y,z` and `intensity` calibration headers. R1 verifies those exact columns and the original table dimensions, then reads the numeric values in the same order. No evaluation choices or thresholds changed. A new, separately sealed workspace is required. Independent code review and all 30 synthetic regressions passed. See the [pre-test amendment, archive identities and source fingerprints](../results/task025c/pretest-amendment-r1.json). The old failure, freeze and acquisition receipts remain part of the record.

**R1 real intake outcome:** the freeze `6ed2f14` passed the calibration-header gate, then stopped on the custody-side split/label count check before construction of anonymous manifests. Fitting, test prediction, unblinding and scoring did not occur. This is an unresolved metadata mapping, not a measured performance result. [Real intake status and next gate](../results/task025c/real/intake-status-r1.json).

## Pre-test amendment R2: separate native-label custody, unchanged scientific comparison

R1 showed that directory-prefix counts cannot establish source object labels. Mere existence of an annotation is not a positive defect. The [prospective R2 design and source fingerprints](../results/task025c/pretest-amendment-r2.json) specify a separate custodian that checks the true native dedicated defect masks; the predictor sees no individual test labels or private custody records. Both original official test splits and all original statistical thresholds are mandatory. The cohort must pass the exact 16/16 training and 19/19 test counts per category before any fit; missing or conflicting evidence stops the run. The 34 synthetic regression tests and an isolated synthetic CUDA kernel passed before any real mask-based admission; this is not a real performance result. See the [exact role sequence](../tools/task025c/PIPELINE.md).

**R2 real intake outcome: blocked before fitting.** Both original archives again passed integrity checks. The separate custodian stopped because a native dedicated defect annotation did not match either predeclared binary encoding. No alternate threshold was tried; the required 16/16 training and 19/19 test counts per class remain unverified. There is no anonymous test manifest, test prediction, truth release to the analyst, or real score. This is an unresolved annotation-encoding issue, not a model result or proof of a defective archive. The [R2 halt receipt](../results/task025c/real/intake-status-r2.json) preserves the exact freeze, stage and evidence fingerprints. No raw data or per-item results are published.

## Pre-test amendment R3: source-defined Boolean support of native annotation luminance

The authors' published evaluation path makes the native encoding operational: the defect-mask loader reads luminance, the test metric receives the normalized value as ground truth, and TensorFlow PR AUC casts that input to Boolean. R3 uses that same nonzero support before and after sealing, with nearest-neighbor resizing and mandatory published count gates unchanged. This is inferred from the [linked author and framework sources](../results/task025c/pretest-amendment-r3.json), not a separately declared contour policy or a numerical comparison with the authors' AuPRC. R2's failure remains explicit. All 41 synthetic tests plus an isolated CUDA check passed before real R3 admission; they are not real performance results.

**R3 real outcome before the cohort seal:** source-compatible native defect-mask decoding passed the required 16/16 training and 19/19 test gate in both products. The 20/12/76 split and normal-only fit/calibration were frozen. Blind inference stopped after 2 of 76 individually receipted outputs when the input decoder refused a source color encoding. The cohort was not sealed or unblinded and no real scores exist. The [R3 stage receipt](../results/task025c/real/prediction-status-r3.json) records file-format evidence, no images or per-item outputs.

## R4 prospective source-frame adapter and full blind retry

The [official author input loader](https://github.com/DawyD/illumination-preserving-rotations/blob/4fb69dc2526579a7677c27e75eae3a0b0000b5de/data/dataloader.py#L308-L317) specifies Pillow grayscale conversion for color source frames in single-channel mode. A header-only inventory found precisely two original encodings (8-bit L and RGB); all 384 prior normal frames and 24 frames from the two individually receipted items were already L, so their decoding is unchanged by construction. The complete R4 population will nevertheless be refit and predicted from scratch; no old predictions are opened or combined. The never-unblinded R3 workspace supplies only the private namespace and frozen input/truth-integrity evidence. All three role manifests and all 1,296 source-frame hashes must match. The [R4 pre-unblinding repair record](../results/task025c/pretest-amendment-r4.json) contains author links, 51 synthetic tests, the offline GPU test and a byte-identical cross-environment image-adapter check, not performance results.
