# TASK-008C2 · ST-NRC 正常缓存机制验证报告

**研究交付为 ACCEPTED_WITH_EXCEPTION，冻结决策为 GO_NORMAL_MECHANISM，正式报告补交待验收。** 研究审查绑定原提交 df28468d746e80dbbb43af26adb749a0b91f82f0，以 GitHub COMMENT 留档。原提交的报告只保留了自检段，遗漏报告主体。本次按现有回执、结果和审查记录补齐正文。H3 为 NOT_AUTHORIZED_NOT_TESTED，独立确认仍为 BLOCKED_INDEPENDENT_CONFIRMATION。[任务授权](https://github.com/xinnan369/anomaly/issues/25) · [独立研究审查](https://github.com/xinnan369/anomaly/pull/26#pullrequestreview-6279637965) · [证据索引](../results/st_nrc_mechanism/README.md)

## 1. 研究目标与执行边界

在现有正常缓存上检验三个问题。有限位置自由度能降低多少正常匹配代价？跨灯共享正常参考身份是否有解释价值？在身份和各灯距离边际固定后，共同偏移标签是否仍有解释价值？本轮使用同类别、同视角的名义 patch 坐标，允许半径 1 的局部搜索。TASK-008C 的固定配准审计仍为 BLOCKED_ALIGNMENT，其 H1/H2 未执行。008C2 采用新的匹配假设，原门槛、结果和历史 STOP 决策继续有效。[任务协议](../instructions/TASK-008C2.md) · [008C 报告](TASK-008C-NRC-MECHANISM-REPORT.md)

原执行仅打开登记的正常训练缓存及必要元数据。新增实验资源下载、深度网络训练、模型前向和特征提取均为 0。未读取官方测试图像、特征或掩膜，也未做真实异常评分、真实 RGB 配准或合成缺陷干预。本次补交为纯文档变更，所有实验结果沿用原提交。[执行状态](../results/st_nrc_mechanism/run-status.json)

## 2. 预登记、首次退出与分阶段封印

| 顺序 | 提交 | 作用 |
| --- | --- | --- |
| 固定父提交 | 1c98d5008d56de5d838d9d68464583d7de2e0e2b | 以 PR #24 的已审查提交为基准 |
| 预登记 | 68939732ad2c139c2deab9f470b23439096a564a | 冻结协议、数学实现、资源上限、虚拟测试、实际置换 |
| 工程修复 | c5bf8303f98067c3023785bbcc0db8e44394538c | 修复 Windows 资源探针的进程句柄宽度和 ctypes 签名 |
| E0 封印 | bc5bd4c41018e6bdb6296cbac0a89e208ee81129 | 将通过的缓存完整性与身份回执绑定到 Git 后才进入拟合 |
| fit 封印 | c47a7e103fc5c49718772e777428f011f5fbaffe | 冻结惩罚系数、尺度中位数及 MAD 后进入校准 |
| calibration 封印 | 947b13868707198f5e567445fdaf55ec9a44aedc | 冻结正常阈值后才读取开发张量值用于评分 |
| 实验交付 | df28468d746e80dbbb43af26adb749a0b91f82f0 | 交付 59 个开发物件的结果及证据 |

首轮审计在 Bird 完成完整 SHA 和拟合缓存扫描（14.13 秒）后调用资源探针失败，退出码为 1。仅修复系统 API 调用，原算法、参数、置换和样本保持冻结。在独立目录重新执行完整审计，后续 fit、calibration、development 的退出状态均为 0。[冻结配置](../results/st_nrc_mechanism/frozen.json) · [置换表](../results/st_nrc_mechanism/permutations.json.gz) · [首轮失败记录](../results/st_nrc_mechanism/first-attempt.md) · [审计封印](../results/st_nrc_mechanism/audit-seal.json) · [拟合封印](../results/st_nrc_mechanism/fit-seal.json) · [校准封印](../results/st_nrc_mechanism/calibration-seal.json)

## 3. 缓存完整性与身份边界

10 份正常训练 NPY 的完整 SHA-256 与历史记录一致，共 42,325,771,520 字节。文件头、长度、FP16 形状、行顺序、固定发布版本、历史编码器和权重绑定均与清单相符。P0 账本与冻结划分对应 180 fit、60 calibration、59 development，共 299 个正常身份。每件含 12 个视角、10 种名义光照和每图 256 个 patch。Dice 有 29 个正常物件，分为 18/6/5，其他类别均为 18/6/6。拟合排除查询自身，仅用其余 17 件，校准和开发共用固定的 18 件 fit 库。阶段数值检查针对 Block8，允许原始范数距 1 不超过 0.005，FP16 转 FP32 后逐 patch 重新 L2 归一。Block4/12 未进入评分。[缓存回执](../results/st_nrc_mechanism/audit.json) · [冻结划分](../results/mechanism_audit/frozen-splits.json) · [P0 物件账本](../results/generalization_audit/object-history.csv) · [阶段范数](../results/st_nrc_mechanism/development-norms.csv)

冻结的重复筛查比较 1,530 个不同 fit 身份对的同视角、同灯、同槽特征。平均余弦达到 0.999，或至少 90% 的 patch 余弦达到 0.9995，均会标记疑似；另对三层完整缓存帧检查跨物件字节相同。物件对的最高平均余弦为 0.98523594，各物件对达到 0.9995 的 patch 比例均为 0，疑似对和跨物件完全相同帧均为 0。筛查范围限于 fit–fit，同一实物的物理唯一性和 fit–development 近重复仍缺乏直接证据。独立审查核对了公开的小表、身份及历史 SHA 记录，未访问本机原始缓存重新散列。[身份对证据](../results/st_nrc_mechanism/fit-identity-pairs.csv) · [独立审查](https://github.com/xinnan369/anomaly/pull/26#pullrequestreview-6279637965)

## 4. 冻结数学、候选与统计

对同类同视角的查询 patch p，令 `b_l(i,u)=||x[l,p]-z[i,l,p+u]||²`，带惩罚距离为 `d_l(i,u)=b_l(i,u)+γ||u||²`。γ 是每类每视角 fit 留一同位置候选平方距离的中位数（下限 1e-6）乘以 0.05。半径 1 的偏移在 16×16 网格内取有效位置，中心始终保留，边角无环绕或 padding。

~~~text
E_ind     = mean_l min_(i,u) d_l(i,u)
E_id      = min_i mean_l min_u d_l(i,u)
E_joint   = min_(i,u) mean_l d_l(i,u)
C_id      = E_id - E_ind
C_spatial = E_joint - E_id
~~~

三个可行域逐步收紧，故 `E_ind ≤ E_id ≤ E_joint`，冲突非负，原尺度下 `E_ind+C_id+C_spatial=E_joint`。仅允许 2e-6 容差内的微小负舍入截零，超差停止。半径 0 时空间冲突为零。冲突描述约束增加的匹配代价，原尺度求和等于普通联合匹配。

| 方法 | 冻结定义 |
| --- | --- |
| T0、T1 | 同位置正常单位均值原型、同位置独立近邻 |
| T2、T3、T4 | 半径 1 的独立匹配、共享物件、共享物件与偏移 |
| r0_shared | 同位置共享物件，等于半径 0 共享物件和偏移 |
| T5 | 对 E_ind、C_id、C_spatial 分别使用 fit 尺度后等权平均 |
| T6 | 只对一个目标灯的参考身份轴做无固定点置换，报告共享身份、联合代价、冲突及沿用真实尺度的 T5。T2 保持不变 |
| T7 | 保持参考身份，只重排一个目标灯合法偏移的整个含惩罚距离槽，报告联合代价、空间冲突及沿用真实尺度的 T5。T2、T3 保持不变 |
| 同罚环控制 | 保留中心，按合法槽集合在同距离惩罚环内换位；单槽不动 |
| 固定消融 | C_id-only、C_spatial-only，以及 T5 去掉任一冲突分支后等权平均 |

两种错配均以 seed 42012 固定，每个物件汇总 10 个目标灯×10 次重复；fit 置换仅在 17 个合法参考身份中构造。T6/T7 和同罚环复用距离库。数学测试核对边界、半径 0、直接平方 L2、共享重标号、边际保持、角色隔离、分解、确定性以及快速和直接归约的一致性。[算法源码](../tools/attribution/st_nrc_math.py) · [虚拟单测](../tests/attribution/test_st_nrc.py)

主效应先对每件的 12 个视角和 256 个 patch 平均，再算类内均值，以该类基线均值为分母，最后对十类等权。H1 用 T1−T2，门槛 5%。H2-id 用 T6 的 E_id−T3，H2-spatial 用 T7 的 E_joint−T4，两者各为 2%。三项都要求至少七类正向且校正区间下界大于零。以 seed 42012 类内整物件配对重采样 10,000 次，跨方法共享权重，按三项主假设给出双侧 Bonferroni 98.3333% 区间。同罚环使用相同分位数作描述性解释门槛，其区间不构成第四项主检验的联合覆盖保证。区间条件于固定的正常库和置换。[统计结果](../results/st_nrc_mechanism/development.json)

## 5. 正常开发结果

| 比较 | 十类宏效应 | 正向类别 | 98.3333% 区间 | 描述 95% 区间 | 结果 |
| --- | ---: | ---: | --- | --- | --- |
| H1 | 8.771% | 10/10 | [7.339%, 10.019%] | [7.589%, 9.802%] | PASS |
| H2-id | 12.023% | 10/10 | [11.226%, 13.008%] | [11.364%, 12.838%] | PASS |
| H2-spatial | 61.078% | 10/10 | [57.739%, 65.024%] | [58.319%, 64.369%] | PASS |
| ring_control | 2.747% | 10/10 | [2.292%, 3.175%] | [2.362%, 3.105%] | PASS |

| 类别 | H1 | H2-id | H2-spatial | 同罚环 |
| --- | ---: | ---: | ---: | ---: |
| Bird | 15.052% | 9.135% | 31.058% | 4.799% |
| Car | 4.048% | 21.158% | 97.429% | 1.319% |
| Cube | 14.631% | 7.945% | 24.764% | 4.801% |
| Dice | 3.168% | 11.231% | 79.844% | 0.895% |
| Doll | 24.641% | 8.576% | 23.339% | 8.444% |
| Holder | 4.188% | 13.249% | 89.762% | 1.241% |
| Motor | 5.477% | 9.204% | 56.515% | 1.088% |
| Ring | 3.316% | 14.089% | 70.125% | 0.842% |
| Teapot | 3.117% | 10.116% | 70.433% | 0.443% |
| Tube | 10.072% | 15.525% | 67.512% | 3.597% |

H1 的方向由嵌套候选集合决定，实测降幅衡量其大小。H2-id 支持正常跨灯参考身份关系具有条件信息，正常亚类和外观身份也可能产生这种差异。全槽错配会破坏零偏移偏好及惩罚结构，61.078% 包含这些影响。固定中心、保持同惩罚环后仍有 2.747% 的增幅，支持正常缓存上的有限偏移标签关系。两种干预的强度不同，数值差异无法作因果分解。现有结果不能确定真实物理位移或缺陷位置。独立审查从 59 件小表复核了四项宏效应，并用独立随机实现检查区间和门槛方向，未重算原始距离库。[逐物件数据](../results/st_nrc_mechanism/development-objects.csv) · [逐类均值](../results/st_nrc_mechanism/development-class-means.csv) · [独立审查](https://github.com/xinnan369/anomaly/pull/26#pullrequestreview-6279637965)

## 6. 正常超阈、固定消融及偏移诊断

尺度按 fit 留一的物件视角 patch 均值计算中位数和 MAD，MAD 下限为 1e-6。原执行未触发尺度下限。正常阈值在每类 6 件校准物件上冻结，patch 用每件 12×256 点的上阶 P99 再取物件间最大值，物件阈值用每件 12 个视角的 patch 峰值均值再取最大值。开发评分按严格大于阈值计数，下表按类等权。阈值只描述现有正常样本上的覆盖，无名义 FPR 保证。[尺度](../results/st_nrc_mechanism/fit.json) · [阈值](../results/st_nrc_mechanism/calibration.json)

| 方法 | 正常超阈 patch 比例 | 正常物件超阈率 |
| --- | ---: | ---: |
| T0 | 0.584% | 18.333% |
| T1 | 0.488% | 15.000% |
| T2 | 0.474% | 11.667% |
| T3 | 0.436% | 11.667% |
| T4 | 0.436% | 10.000% |
| r0_shared | 0.466% | 15.000% |
| C_id | 0.572% | 1.667% |
| C_spatial | 0.576% | 13.667% |
| T5 | 0.477% | 10.333% |
| T5_without_id | 0.480% | 10.333% |
| T5_without_spatial | 0.427% | 5.000% |
| T6_T5 | 0.582% | 12.000% |
| T7_T5 | 0.602% | 6.667% |

T5 有 6/59 件超阈，去掉空间冲突后的固定消融有 3/59 件。T5 的正常覆盖相对于 T4 无明显优势，开发集偏低的正常超阈率不足以选择真实异常评价中的方法。按类别和视角均值，内部 patch 的独立及联合中心比例为 86.38% 与 88.61%，边界为 96.03% 与 97.84%。空间冲突为零的比例内部为 65.63%，边界为 70.97%。边界搜索槽较少，各灯偏移和距离需要结合候选数解释。这些量描述冻结匹配器选出的离散槽位。[分视角与边界诊断](../results/st_nrc_mechanism/development-patch-diagnostics.csv) · [分灯诊断](../results/st_nrc_mechanism/development-lamp-diagnostics.csv)

## 7. 实际资源、运行命令与证据

Windows CPU，Python 3.13.2、NumPy 2.3.5、OpenBLAS 0.3.30，四个 BLAS 线程，距离库按最多 64 patch 分批。每阶段预算为 5,400 秒、峰值工作集 8 GiB，未触发。四个成功阶段合计 2,444.43 秒（40.74 分钟），另有首轮退出。执行未使用 GPU，新 GPU 前向及特征计算为 0。

| 阶段 | 实际规模 | 壁钟秒 | 进程峰值工作集 GiB |
| --- | --- | ---: | ---: |
| 审计 | 10 份缓存与 1,530 个 fit 对 | 161.26 | 2.57 |
| 拟合 | 180 件 | 1,318.26 | 1.36 |
| 校准 | 60 件 | 487.45 | 1.63 |
| 开发 | 59 件 | 477.45 | 1.63 |

各阶段首个完整视角查询的检索耗时约 0.438、0.538、0.462 秒（fit、calibration、development）。读取与转 FP32、归一化的现有计时分别累计约 34.29、45.59、44.95 秒，包含 CPU 工作且无法分离实际磁盘 I/O。审计重试时已访问过的 Bird 完整文件哈希耗时 2.56 秒，其余九类在 6.65–11.23 秒之间。页缓存状态未控制，原记录没有纯物理磁盘吞吐、受控冷暖对照或公平端到端时延对比。按网格内有效偏移槽计数，18 个参考件的每查询物件特征点积约 3.51 G MAC，未计 I/O、归约或置换；置换不重复计算特征点积。[审计日志](../results/st_nrc_mechanism/audit.log) · [拟合日志](../results/st_nrc_mechanism/fit.log) · [校准日志](../results/st_nrc_mechanism/calibration.log) · [开发日志](../results/st_nrc_mechanism/development.log)

原执行命令如下。实际输出位于 E:/date/task-008c2-st-nrc-verified。按阶段分别运行，下一阶段开始前将上一阶段 JSON 散列和运行提交写入并提交对应封印。另行复算需要独立输出目录，并保留阶段顺序。

~~~powershell
$env:OPENBLAS_NUM_THREADS = '4'
$env:PYTHONUTF8 = '1'
$shared = @('--manifest','D:/vicad-syn/task-002-stage2/dataset/jsons/meta_unsupervised.json',
            '--stage004','D:/vicad-syn/task-004','--output','E:/date/task-008c2-st-nrc-verified')
python -B -u -m tools.attribution.st_nrc_run audit @shared
python -B -u -m tools.attribution.st_nrc_run fit @shared
python -B -u -m tools.attribution.st_nrc_run calibration @shared
python -B -u -m tools.attribution.st_nrc_run development @shared
python -B -m unittest discover -s tests/attribution -p test_st_nrc.py
~~~

原提交执行方记录 8 项 ST-NRC、5 项 NRC 前置回归和 4 项历史缓存清单测试通过，并核对阶段封印、输出有限性、外部哈希与逐物件效应。独立审查核对代码、小表及公开记录，原始特征、GPU、外部大文件和所有二进制置换未由独立审查方重跑或逐一重验。本次只检查文档路径、相对链接和 Git 差异。[外部文件索引及 SHA-256](../results/st_nrc_mechanism/external-hashes.json)

## 8. 结论、局限与停止条件

三项预登记门槛及同罚环控制支持在既有正常缓存上继续研究，科研状态为 GO_NORMAL_MECHANISM。H3 所问的缺陷掩盖风险未获授权，当前没有真实缺陷定位、AUROC、AUPRO、跨视角对应或论文原创性的验证证据。各类仅 5–6 件开发正常物件，缓存都曾在项目中使用，独立确认继续阻塞。未知正常亚类、低纹理、镜面反射与遮挡仍限制解释。TASK-008D/E 未启动，原 PR #26 保持开放草稿，等待本次文档补交验收。
