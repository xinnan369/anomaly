# TASK-007A · 冻结循环主干与异常动力学证伪

按 [Issue #13](https://github.com/xinnan369/anomaly/issues/13) 授权，从 TASK-006B-LRI 已验收提交 `7de75baac45139d9cb1d999c74f26852bcff3a04` 独立执行。006B-LRI 科研交付获验收，完整协方差路线为 STOP_FULL_COVARIANCE。本轮冻结协议与 RGB 场景清单提交为 `ae7158c2daf98454a5fb70825665e70da9fbdf0e`。本轮取原始权重的固定 5–8 block 窗口，仅做冻结前向及正常统计。[上阶段验收](https://github.com/xinnan369/anomaly/pull/12#pullrequestreview-6240550483) · [冻结协议](../instructions/TASK-007A.md) · [结果索引](../results/looped_backbone/README.md)

## E0 工程与输入

复用固定 M²AD 发布的正常图像、同一 224×224 预处理、DINOv2 ViT-B/14 reg4 和完整 261×768 token。FP32 的 K=1 Block 4/8/12 相对 MultiLayerBackbone 最大绝对差均为 0。历史 FP16 特征的最大绝对差为 0.00048828125，本轮单次 FP16 舍入误差最大值为 0.0002440214。该离散级差满足冻结合计舍入与 FP32 容差。历史特征只用于该回归核对，循环从新读入的正常 RGB 隐藏态开始。[小样本回归](../results/looped_backbone/smoke.json)

独立范数复核中，归一化后 patch 范数范围为 0.9999998212–1.0000001192，Block 4/8/12 原始 token 平均范数分别为 3.1562、13.1665、128.7986。完整 token 顺序和冻结权重前后 SHA-256 一并核查。后补诊断只在独立小样本运行，主运行分数仍使用启动时加载的实现。[范数诊断](../results/looped_backbone/norm-smoke.json) · [独立回执](../results/looped_backbone/norm-smoke-receipt.json)

## 循环、普通层间和非递归对照

设 $G=F_8\circ F_7\circ F_6\circ F_5$，原始状态 $s_1=G(h_4)$，追加状态 $s_2=s_1+0.5[G(s_1)-s_1]$。评分读出 $\phi$ 先做末端 LayerNorm、再移除 CLS 和四个 register、再对各 patch 做 L2 归一化。循环方向信号 $u=\phi(s_2)-\phi(s_1)$ 以相对于正常中心的平方距离评分。后缀 9–12 从各自终态计算。原始 8→12 方向读出、相同外观的无动态对照、以及同为 16 次 block 的跳层非递归对照用于分别检验普通层间变化、额外评分分支和附加计算量。原始 4→8 方向另列，保留与首轮共享的四层锚点。

## 数据与口径

十类使用既定 180 个 fit、60 个正常阈值校准和 59 个正常开发物件。正常样本在 000/180 两个视角、十灯下读取。持续异常与单灯强的幅度固定，4×4 与 2×2 ROI 使用同中心；单灯亮度、clean 为正常对照。同一 RGB、灯位和 ROI 输入给所有方法。十灯等权响应用于主分析，主候选另列预冻结的 max 和 top2。两视角仅为本实验子集。

静态分支参考为方向归一化的匹配原型，变化分支参考为有方向状态差的正常中心。所有分支使用相同的 leave-one-out 阶段、标准化方法和独立校准。P95/P99 都为六个校准物件中的最大值，误报分辨率约为 1/6。计算保持物理物件为独立单位，ROI AP 和背景排名预算召回先对固定场景与视角在物件内均匀汇总，再按类别等权。区间为 10,000 次类别内整物件配对抽样，seed 42008，类别样本少且区间无多重比较校正。循环偏离为从正常方向中心的平方距离，双向异常和静态遮蔽都可保留。

## 成本与复现

K=1/2/3/4 分别执行 12/16/20/24 次 block。调用数用 block hook 在正常小批上核对。非递归对照执行原始 12 次和共享 h4 的附加后缀 4 次。该对照有跳层分布差异。融合评估一次共享前缀、原始路径及第一追加窗口，总计 28 次 block 计算，包含两个不同终态的后缀和跳层分支。按 token 数 261、宽度 768、MLP 比 4，仅估计 block 矩阵乘，公式为 `24·N·D² + 4·N²·D`，每次乘加计两次。12/16/20/24 次约为 46.85/62.46/78.08/93.69 GFLOPs 每帧。估算省略归一化、激活和预处理。设备可能共享，时延只记录当次资源成本。单视角 fit 临时 FP16 读出约 0.85 GB，无全量隐藏态缓存。

冻结前向采用现有 WSL2 锁定环境及本机 RTX 3090。输入文件、参数与报告回执保留在 `E:/date/task-007a`，执行前后核对权重及内存状态哈希。新增实验资源下载和新训练为零。复现使用新输出目录。

```powershell
wsl -d Ubuntu-22.04 --exec env HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 /home/xinnan/.local/venvs/vicad-task-002-stage2/bin/python -B -u -m tools.attribution.looped --manifest /mnt/d/vicad-syn/task-002-stage2/dataset/jsons/meta_unsupervised.json --initial /mnt/d/vicad-syn/task-002-stage2/dataset --bird /mnt/e/date/task-004-bird --holdout /mnt/e/date/task-004-holdout --weight /mnt/d/vicad-syn/task-002-stage2/inputs/weights/dinov2_vitb14_reg4_pretrain.pth --upstream /mnt/d/vicad-syn/task-002-stage2/inputs/upstream --frozen /mnt/d/vicad-syn/task-004/run-v2 --output /mnt/e/date/task-007a/main
```

## E1–E4 主结果

主任务覆盖十类、两视角、59 个物件的配对比较。主候选 A4 的宏平均 ROI AP 为 29.63%，1% 背景排名预算召回为 23.65%。普通层间变化对照分别为 29.20% 和 24.85%，无动态对照为 26.46% 和 20.04%。表中差值均以 A4 减对照，区间来自相同物件抽样。[配对数据](../results/looped_backbone/paired.csv) · [逐类效应图](../results/looped_backbone/effects.pdf)

| A4 对照 | 主 ROI AP 差及 95% 区间（百分点） | AP 正向类别 | 1% 背景预算召回差及 95% 区间（百分点） |
| --- | ---: | ---: | ---: |
| 普通 Block 8→12 动态，共享外观及分支数 | +0.43 [−0.52, +1.43] | 7/10 | −1.21 [−3.13, +0.69] |
| 相同外观，省略动态 | +3.17 [+1.83, +4.56] | 10/10 | +3.60 [+1.50, +5.81] |
| 原始 Block 8/12 外观 | −4.39 [−5.53, −3.25] | 2/10 | −8.06 [−10.15, −6.06] |
| 16 次 block 非递归对照 | −15.42 [−17.41, −13.37] | 0/10 | −17.67 [−20.79, −14.54] |

循环终态外观 A1 相对原始 A0 为 −4.46 个百分点，10/10 类减少。单列 s2 与原始 Block 8 为 −4.65，循环后缀与原始 Block 12 为 −3.72，循环方向评分与普通 8→12 方向评分为 −8.07。共享原始外观 A0 时，加入循环方向相对加入普通方向为 −0.90 [−1.83, −0.02]。阻尼对直接循环的主效应为 +0.07 [−0.63, +0.79]。更新除以 0.5 后，重新应用相同的稳健标定规则，主 AP 和预算召回差均为 0。循环方向在对应较弱外观支路中有补充作用，尚无超越普通层间变化的独立证据。[全部类别与方法](../results/looped_backbone/scenes.csv)

## E5–E6 持续干预、误报与机制

相对普通层间变化对照，十灯强在 2×2 patch ROI 的 AP 差为 +0.45 [−1.09, +1.93] 个百分点，4×4 为 +1.82 [+1.18, +2.47]，两者满足 −2 个百分点的持续异常下限。正常 clean 超阈率为 23.67% 和 24.00%，差 −0.33 [−4.33, +3.33] 个百分点。单灯亮度的对应差为 −2.00 [−6.00, 0.00]。实际正常误报约 24%，独立六物件上阶阈值的标称 P95 不能视为实测 5% 误报率。

主场景 A4 的 ROI、近邻、远区相对 clean 的标准化评分增量均值为 1.928、0.311、0.037。普通层间变化对照为 2.048、0.263、0.044，局部 ROI 增量较弱而近邻增量较高。正常开发的循环前后归一化 patch 余弦均值为 0.9726，循环更新与普通更新的 RMS 均值为 0.2341 和 1.1282，原状态相对更新范数均值为 0.3202，循环与首轮更新的方向余弦均值为 0.0783。重复变换改变了方向和响应范围。更新范数变小、表示相似，仍不足以建立更强的异常区分。

A4 在主物件聚合下，单灯弱与四灯强的两视角合成 ROC 分别为 0.514 与 0.584。59 个单灯弱物件的峰值均发生数值变化，排序区分仍接近随机。十灯强小／大 ROI 的 ROC 为 0.960／0.981，说明更强的空间和光照覆盖能改变物件排名。主场景 A4 的灯间 max/top2 附带 AP 为 79.34%／61.91%。它们只作为预登记敏感性，未与其他方法做同等灯聚合比较，主决策继续使用等权十灯。四种物件聚合和正常阈值均随结果交付。[阈值及物件索引](../results/looped_backbone/README.md)

## 运行回执与验收决策

主过程于 2026-12-08 退出码 0，处理 5,980 张唯一正常图及 3,186 张合成替换帧，产生 27,434 条逐视角评分和 10,266 条主要场景逐物件行。另有 E0、容量和成本小批读出。十类总用时 878.5 秒，含图像读取、哈希、前向及评分。RTX 3090 主过程 PyTorch 峰值分配 3.11 GiB，运行中一次 Linux 进程 VmHWM 采样 1.48 GiB。小批十灯前向跨类别时延中位数为原始 41.9 ms、阻尼 K2 53.2 ms、直接 K2 53.6 ms、非递归 54.3 ms、K3 65.7 ms、K4 79.6 ms。阻尼追加步骤的相对更新中位数由 K2 的 0.320 降至 K4 的 0.231，同一口径的初始状态余弦由 0.691 降至 0.555，原始状态范数继续增长。这些小批结果不支持以“收敛”概括后续状态，也不构成独占时延排名。[成本](../results/looped_backbone/costs.csv) · [轨迹](../results/looped_backbone/trajectory.csv)

M²AD 发布固定在 05abc5d03167354a7ef98541236b5c0bd00abadf，源码固定在 a606aa0e1614f23dad70da26430dd66095192141。执行时验证上游跟踪文件无差异，骨干文件与张量前后哈希通过。运行环境为 WSL2 Ubuntu 22.04、PyTorch 2.2.2+cu121。正常身份根据固定清单隔离，校准／开发均未参与参考拟合。未读取官方异常测试图和标签。新增实验资源下载、训练和官方异常评价均为零。运行与发布的文件索引提供 SHA-256。[执行回执](../results/looped_backbone/receipt.json) · [仓库外证据](../results/looped_backbone/external-hashes.json)

**工程回归通过，科学推进门槛未通过。** 匹配普通动态的 AP 不达 +2 个百分点且区间跨零。同时落后原始外观与同预算对照，召回方向也未同时满足。无动态、持续、clean 和增益四项门槛通过。停止把当前固定窗口和循环轨迹作为核心创新。研究证据限于隔离正常物件与冻结合成场景。同预算对照包含跳层分布变化，59 个开发物件的描述性区间无多重比较校正，结果无法裁定其他循环架构或真实缺陷的表现。任务待独立验收，按 PR #12/#10/#6 的堆叠关系提交。

## 复算与提交自检

使用同一 WSL Python 执行 `-B -m tools.attribution.looped_summary --runs /mnt/e/date/task-007a/main --output /mnt/e/date/task-007a/summary`，先重算每类输入索引、轨迹及评分哈希，再汇总配对结果。图从 `paired.csv` 经 `tools.attribution.looped_plot` 生成。固定随机种子 42008 同时用于 RGB 场景和 10,000 次分层配对重采样。

使用现有锁定环境运行 unittest，覆盖 `tests/attribution`、`tests/comprehensive`、`tests/vicad_refinement`、`tests/vicad_syn`、`tools/environment` 与 `tools/audit`，94 项通过。新增模块通过 Ruff。Git 差异、166 个 Markdown 相对路径、26 个交付文件哈希、44 个外部证据哈希、11 个源码指纹以及新增内容的大文件和密钥模式检查通过。相对精确父提交，404 个未涉及的既有路径保持相同 blob，既有研究产物未改。分支为 `codex/task-007a-looped-backbone`。[测试日志](../results/looped_backbone/tests.log) · [源码指纹](../results/looped_backbone/source-hashes.json)
