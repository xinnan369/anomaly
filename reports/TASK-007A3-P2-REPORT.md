# TASK-007A3-P2 · 冻结真实缺陷探索性验证

执行 [Issue #19](https://github.com/xinnan369/anomaly/issues/19)，精确父提交为 `b63dfd29e302ccdbe7d68b4ec103c4c8b90af087`。P0/P1 获 ACCEPTED_WITH_CLARIFICATIONS。独立确认仍为 BLOCKED_INDEPENDENT_CONFIRMATION。保留完整协方差、固定循环、固定 P7 核心主张的停止决定，子类 H3 缺可信映射。真实数据已用于早期正式评价，本轮不提供独立泛化证据。[P0/P1 验收](https://github.com/xinnan369/anomaly/pull/18#pullrequestreview-6262641862) · [P2 协议](../instructions/TASK-007A3-P2.md) · [结果索引](../results/real_defect_evaluation/README.md)

## E0 工程验证与读出

固定 RTX 3090 / WSL2 和已有 PyTorch 2.2.2+cu121，权重、源码、数据和正常划分按已验收 SHA 绑定。冻结 DINOv2 261 token，保留完整 CLS 和 register 于主干，评分读取时才 LayerNorm、去除 5 个特殊 token 并 L2。普通 4/8/12 及 A2 共用读出和路径包遇同输入的最大差为 0。历史 FP16 缓存差在旧量化容差内。动态分支以 FP32 层差后转 FP16，P7 的 4→T 真正运行跳层。P10/P4 单路径各 12 次 block，P7 与各路径共享前向为 16 次。

首轮预查在加载主干前遇到 Windows 工作树的 Git 路径不能由 WSL Git 解析。保留失败回执，改从 Windows Git 读取提交身份，采用独立输出后复验。测试 105 项通过，包含虚拟或合成用例。精确 AP 的 CPU 与 CUDA 同分组数组、零权重、极端复制、退化和缺失测试通过。ADEval 1.1.0 的固定 50 条带在同边界整物件显式重复下，0.30 差 2.78e-17，0.05 差 0。目标规模的 42,147,840 像素探针包含 342,218 个正阈值，表构建 5.33 秒，64 次 GPU 抽样 0.195 秒，线性外推 10,000 次约 30.5 秒。精确 AP 的常量和排序域而非原始测试分数确定该预算。[E0 回执](../results/real_defect_evaluation/preflight.json)

## E1–E2 样本、拟合和评价口径

拟合只用 180 正常物件，阶段内校准 60，正常开发 59 无新增模型选择。正常视角参考为 18 件的静态单位或动态算术中心，以留一视角峰值确定中位数/MAD，固定量化、等权后统一聚合。阈值来自六个独立正常物件的像素上阶 P99 最大值和物件分最大值。测试物件在 12 视角十灯下评分，Pixel AP 使用 224×224 掩膜并集的类内池化，不平均逐物件 AP。各方法共用身份顺序和同分组处理，标签只进入后置评价。I-AUROC 使用上游在 evaluator 中由融合掩膜重定义的标签，元数据标签诊断另列。新聚合映射采用视角图最大值、物件取全视角均值，和原版归档聚合分开。现有历史阈值不具备可比条件。

两项主要比较的整物件重采样以类别和正常／异常标签分层，同一次抽样跨方法共用权重，不重复逐像素选取。Pixel AP 在所有正阈值处保存每物件阳性数与累计总数，矩阵统计等价于整数复制，计算保留同分组。ADEval 重采样固定全类分数条带边界，复制原物件区域权重。两个主要区间为 Bonferroni 双侧 97.5%；其他为 95% 描述。两视角控制用全物件 12 视角阈值，其他十视角干净，持续合成定位与真实 Pixel AP 分表。

## E2 完整矩阵与主结果

699 个物件的 83,880 张真实输入、8,388 个融合视角及 420,876,288 个评价像素全部进入同口径比较，结果覆盖 270 个类别×方法组合。新方法的视角标签以融合掩膜是否非空判定，和融合元数据共相差 1,820 个视角，P10/Top2 两种口径的 I-AUROC 分别为 64.365% 和 66.621%。宏结果按类等权，下表均为百分比。 [完整矩阵](../results/real_defect_evaluation/metrics.csv) · [宏结果](../results/real_defect_evaluation/macro.csv)

| 方法 | Pixel AP | O-AUROC | I-AUROC | AUPRO@0.30 | AUPRO@0.05 | 正常像素超阈面积 | 正常物件超阈率 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| P10/top2 | 0.725 | 77.376 | 64.365 | 69.524 | 30.039 | 0.539 | 11.500 |
| P10/mean | 0.601 | 76.507 | 64.755 | 66.320 | 28.412 | 0.562 | 9.500 |
| P4/top2 | 0.938 | 84.199 | 67.061 | 76.563 | 42.435 | 0.574 | 10.500 |
| P7/top2 | 0.484 | 73.476 | 62.802 | 67.171 | 26.405 | 0.498 | 13.000 |
| P10_no_delta/top2 | 0.835 | 75.956 | 63.641 | 68.566 | 29.158 | 0.525 | 8.500 |

### 主候选逐类别

| 类别 | Pixel AP | O-AUROC | I-AUROC | AUPRO@0.30 | AUPRO@0.05 | 正常像素超阈面积 | 正常物件超阈率 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Bird | 0.228 | 74.000 | 61.430 | 78.937 | 30.373 | 0.648 | 10.000 |
| Car | 0.054 | 64.600 | 61.917 | 58.750 | 15.405 | 0.060 | 0.000 |
| Cube | 0.291 | 66.900 | 58.801 | 78.702 | 38.649 | 0.940 | 25.000 |
| Dice | 1.278 | 98.100 | 78.054 | 70.679 | 31.479 | 0.791 | 10.000 |
| Doll | 0.521 | 49.000 | 54.700 | 59.014 | 12.968 | 0.415 | 10.000 |
| Holder | 0.025 | 98.163 | 65.869 | 69.728 | 18.338 | 0.691 | 25.000 |
| Motor | 3.923 | 74.300 | 65.689 | 74.691 | 52.651 | 0.000 | 0.000 |
| Ring | 0.047 | 86.200 | 68.237 | 79.524 | 42.344 | 0.553 | 10.000 |
| Teapot | 0.831 | 86.800 | 67.286 | 75.760 | 43.905 | 0.220 | 0.000 |
| Tube | 0.056 | 75.700 | 61.670 | 49.456 | 14.274 | 1.078 | 25.000 |

## E3 预登记决策

| P10/Top2 对照 | Pixel AP 差（百分点） | 正向类别 | 双侧 97.5% 配对区间（百分点） |
| --- | ---: | ---: | ---: |
| P10/mean | +0.125 | 5/10 | [−0.191, +0.386] |
| P4/top2 | −0.212 | 2/10 | [−0.829, +0.167] |
| P7/top2 | +0.241 | 10/10 | [+0.067, +0.521] |
| P10_no_delta/top2 | −0.109 | 8/10 | [−0.211, −0.023] |

两项主比较均未通过。P10/Top2 对 P10/Mean 只增加 0.125 个百分点的 Pixel AP，5/10 类正向。0.30 与 0.05 上的 AUPRO 分别增加 3.204 和 1.627 个百分点，这种指标差别不补足主门槛。相对 P4/Top2 的 Pixel AP 下降 0.212 个百分点（2/10 类正向），AUPRO@0.30 下降 7.039 [−7.720, −6.378]、AUPRO@0.05 下降 12.397 [−13.342, −11.459] 个百分点（95% 区间），超过 −1 个百分点的非劣界。全部主安全性比较的正常面积上界低于 +1 个百分点。P10 对 P7 的 Pixel AP 及两项 AUPRO 通过非劣边界，P7 仍为已停止机制的对照。P10 对同外观无方向模型的宏 Pixel AP 为 −0.109 个百分点，95% 区间 [−0.193, −0.033]。虽然其中 8 类点差为正，Motor 为 −1.214、Teapot 为 −0.138 个百分点，宏净值为负。停止以本次 P10/Top2 或长层差作为核心方法路线。 [全部效应与边界](../results/real_defect_evaluation/effects.csv)

主候选、两项主对照、P7 和同外观双分支在所有类别分别取得完整 10,000 个有效精确 AP 抽样，共 50 组，未触发时间上限。最大正阈值数为 33,928，最大精确表 18,999,680 字节，单类别单方法最大抽样用时 0.60 秒。固定全类 score 范围的 ADEval 点估计与每物件直方图重构一致。固定边界用于bootstrap，具体积分、归一化和低误报曲线均沿用冻结协议。

### 光照与正常对照

P10 的 Top2 从 2 灯到 10 灯 O-AUROC 为 76.11%→77.38%，I-AUROC 为 64.08%→64.37%。2 灯下与均值完全一致，完整十灯与不同排列的重复只记一次。中间灯数用三组固定前缀的描述均值，完整掩膜从未按灯数改写，结果不用于选择聚合或推断物理可见性。正常 12 视角阈值的 clean 像素超阈面积和物件超阈率分别为 0.539% 和 11.5%。P10/Top2 的局部亮度／四灯增益宏面积相对 clean 增加 0.0014／0.0022 个百分点，宏物件超阈率均没有变化。持续十灯合成代理的 patch ROI AP 为 98.75%，12 视角物件超阈率为 47.5%，这与真实 Pixel AP 的 0.725% 指标口径及数据不同。 [灯数](../results/real_defect_evaluation/subset-macro.csv) · [正常对照](../results/real_defect_evaluation/controls-macro.csv)

### 存档参考，按共同类别覆盖

| 参考 | 类别数 | Pixel AP | AUPRO@0.30 | AUPRO@0.05 | O-AUROC（归档分数） | I-AUROC（归档分数） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| INP-Former | 10 | 8.927 | 91.881 | 69.058 | 85.130 | 77.086 |
| Dinomaly | 9 | 5.493 | 90.946 | 74.731 | 94.167 | 86.923 |
| Dinomaly-stabilized | 1 | 23.520 | 92.177 | 67.672 | 82.500 | 79.787 |
| TASK005_B2 | 10 | 1.254 | 79.282 | 39.983 | 81.046 | 68.546 |
| TASK005_B4 | 10 | 1.759 | 82.116 | 46.101 | 81.695 | 70.254 |
| TASK005_B6 | 10 | 1.841 | 82.204 | 46.677 | 82.434 | 69.247 |

Dinomaly 原版排除 Doll（OFFICIAL_FAILED），Dinomaly-stabilized 仅列 Doll。与原版共同九类时 P10/Top2 的 Pixel AP、AUPRO@0.30/@0.05 为 0.748%/70.692%/31.935%，和 INP-Former 以及 TASK-005 对照则使用共同十类。全量校验 50 条可用历史记录的 seed 42、掩膜像素、类／视角／物件身份与数组哈希。参考表同时保留原存档分数和适配的视角图最大、物件视角均值指标，历史正常阈值分列为不可比。 [历史参考](../results/real_defect_evaluation/historical.csv)

## E4 运行顺序、耗时和回执

冻结代码和 E0 提交为 `4c5675f5866482f7f2af7e233c149beb9c199475`。拟合及校准使用 28,800 张正常输入，约 49.30 分钟，CUDA 峰值分配 2.18 GiB。十类 270 个阈值提交 `b75f08d50c1ae290b3295680786117e171d155bc` 后才启动测试，评分及固定控制约 97.58 分钟，峰值分配 0.66 GiB。统计约 28 分钟，存档参考约 19 分钟。E0、拟合、测试的骨干张量 SHA-256 相同。正常拟合、唯一真实评分、统计、汇总和历史复核退出码均为 0。实验资源下载 0 字节，深度网络训练 0 次。大型缓存和日志在 E:/date/task-007a3-p2/attempt-2。 [拟合回执](../results/real_defect_evaluation/fit-receipt.json) · [阈值](../results/real_defect_evaluation/normal-thresholds.json) · [唯一评分回执](../results/real_defect_evaluation/test-receipt.json)

以下为实际执行入口，复算需使用新外部目录，并保持三个阶段的提交身份及先冻结阈值的顺序。

~~~powershell
wsl -d Ubuntu-22.04 --exec env HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OPENBLAS_NUM_THREADS=2 /home/xinnan/.local/venvs/vicad-task-002-stage2/bin/python -B -u -m tools.attribution.p2_run --manifest /mnt/d/vicad-syn/task-002-stage2/dataset/jsons/meta_unsupervised.json --initial /mnt/d/vicad-syn/task-002-stage2/dataset --bird /mnt/e/date/task-004-bird --holdout /mnt/e/date/task-004-holdout --weight /mnt/d/vicad-syn/task-002-stage2/inputs/weights/dinov2_vitb14_reg4_pretrain.pth --upstream /mnt/d/vicad-syn/task-002-stage2/inputs/upstream --frozen /mnt/d/vicad-syn/task-004/run-v2 --output /mnt/e/date/task-007a3-p2/attempt-2 --phase fit --commit $sha
wsl -d Ubuntu-22.04 --exec env HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OPENBLAS_NUM_THREADS=2 /home/xinnan/.local/venvs/vicad-task-002-stage2/bin/python -B -u -m tools.attribution.p2_run --manifest /mnt/d/vicad-syn/task-002-stage2/dataset/jsons/meta_unsupervised.json --initial /mnt/d/vicad-syn/task-002-stage2/dataset --bird /mnt/e/date/task-004-bird --holdout /mnt/e/date/task-004-holdout --weight /mnt/d/vicad-syn/task-002-stage2/inputs/weights/dinov2_vitb14_reg4_pretrain.pth --upstream /mnt/d/vicad-syn/task-002-stage2/inputs/upstream --frozen /mnt/d/vicad-syn/task-004/run-v2 --output /mnt/e/date/task-007a3-p2/attempt-2 --phase test --commit $sha
wsl -d Ubuntu-22.04 --exec env HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OPENBLAS_NUM_THREADS=2 /home/xinnan/.local/venvs/vicad-task-002-stage2/bin/python -B -u -m tools.attribution.p2_evaluate --manifest /mnt/d/vicad-syn/task-002-stage2/dataset/jsons/meta_unsupervised.json --initial /mnt/d/vicad-syn/task-002-stage2/dataset --bird /mnt/e/date/task-004-bird --holdout /mnt/e/date/task-004-holdout --output /mnt/e/date/task-007a3-p2/attempt-2
wsl -d Ubuntu-22.04 --exec env HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OPENBLAS_NUM_THREADS=2 /home/xinnan/.local/venvs/vicad-task-002-stage2/bin/python -B -u -m tools.attribution.p2_summary --runs /mnt/e/date/task-007a3-p2/attempt-2 --output /mnt/e/date/task-007a3-p2/attempt-2/publication
wsl -d Ubuntu-22.04 --exec env HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OPENBLAS_NUM_THREADS=2 /home/xinnan/.local/venvs/vicad-task-002-stage2/bin/python -B -u -m tools.attribution.p2_reference --manifest /mnt/d/vicad-syn/task-002-stage2/dataset/jsons/meta_unsupervised.json --initial /mnt/d/vicad-syn/task-002-stage2/dataset --bird /mnt/e/date/task-004-bird --holdout /mnt/e/date/task-004-holdout --runs /mnt/e/date/task-007a3-p2/attempt-2 --output /mnt/e/date/task-007a3-p2/attempt-2/historical --task002 /mnt/d/vicad-syn/task-002-stage2/evaluations --task005 /mnt/e/date/task-005/official-attempts/restart-20261125-071848/evaluation --ablation /mnt/e/date/task-005/ablation --frozen /mnt/d/vicad-syn/task-004/run-v2 --stabilized /mnt/d/vicad-syn/task-002-stage2/doll-stabilized-20261122/re-evaluation
~~~

状态为执行完成、研发门槛失败、待独立验收。独立确认和可信子类仍阻塞，007B/C 未启动。

### 自检及复算

在同一冻结评分数组上用 sklearn 独立复算 Car 和 Motor 的 P10/Top2。两类点估计分别使用 42,147,840 个像素，与原结果差为 0。抽样编号 0 和 9,999 的加权复核，最大绝对差 3.26e-19。仅重算统计，无新增模型前向。检查阶段顺序、主指标、配对区间、历史文件、相对链接及 SHA-256。[复算结果](../results/real_defect_evaluation/independent-AP-check.json)

最终自检通过 Ruff、Git 差异、186 个 Markdown 相对链接、26 个发布证据哈希及敏感信息和大文件扫描。外部索引共 271 条，其中 120 个正常参考文件的 SHA-256 由测试进程逐视角验证。相对精确父提交，581 个既有非状态路径的 Git blob 保持一致。交付路径 43 个，分支 codex/task-007a3-p2，依赖 PR #18/#16/#14/#12/#10/#6。
