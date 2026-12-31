# TASK-025C | CSEM-MISD 两类真实工业外部探索

**当前：协议和模拟流程已交付，真实实验未出结果。** [执行指令 #79](https://github.com/xinnan369/anomaly/issues/79)、[预注册](../instructions/TASK-025C.md)、[输入规格与阈值](../results/task025c/protocol.json)、[运行入口](../tools/task025c/PIPELINE.md)、[草稿 PR #80](https://github.com/xinnan369/anomaly/pull/80)。#78 的固定父提交是 `dbbbf2ada8b6b706f3e0129a3acf259b1fff350e`。不改历史 / P 方案，不启动 025D，不合并。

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

**最新状态：获取暂停，未开始真实实验。** 本机合法直连已证明可用但实测速率低，保留断点；按最新安排暂停源站传输。独立云端的正式下载链接普通 GET 经单次核验返回 HTTP 403，没有收到归档内容，未换出口、未启动云端中转。现有少量本机字节不能解盲、不能替代任何一个完整包。恢复所需材料仍仅为本页所列两个可核准的原始归档，或另行批准恢复已留存的本机直接下载。提交冻结协议仍是 `9c074a7`，草稿报告不作结果判定。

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
