# TASK-009B · 跨视角排序保护型正常分数校准

**PARTIAL / BLOCKED_C2_REGRESSION，等待独立审查。** [授权](https://github.com/xinnan369/anomaly/issues/31) · [冻结协议](../instructions/TASK-009B.md) · [证据索引](../results/score_calibration/README.md)

## 结论与执行边界

完成预检与正常拟合。校准到 Cube 时，旧标准化分数的物件判定与共同单位判定有一件不同，冻结程序退出。没有封存 calibration，没有打开 development 分数。H1、H2、风险护栏和自适应相对固定收缩的价值均不可判定。没有以数值误差小为由忽略布尔回归失败。

[009A 研究验收](https://github.com/xinnan369/anomaly/pull/30#pullrequestreview-6309679121) 为 ACCEPTED_WITH_CLARIFICATIONS / MIXED，属于 COMMENT。ABC 的有符号分摊不代表可恢复的性能。已见集 raw T2 与 cal T2 的历史 AP 仅是问题来源。本次没有打开测试图、特征、掩膜或重新计算测试指标。所有既有 STOP、STOP_FULL_ST_NRC、BLOCKED_ALIGNMENT 及 BLOCKED_INDEPENDENT_CONFIRMATION 保留。

## 资产及阶段顺序

| 阶段 | 提交或运行依据 | 实际结果 |
|---|---|---|
| 父版本 | 29c3ac8067960715e0ea1379801b4e49f74a30e5 | PR #30 精确 head |
| 协议与主程序 | a8147c52210a435aff78edb4e81d14e8f8540a50 | 真实拟合前冻结，10 项虚拟测试通过 |
| 预检及抽样封印 | 36a4da3d0344d5a8ff8bb539f4c063300bb6f08f | 30 包、20 份抽样文件，未用于评分 |
| 拟合封印 | 64575536caef28b9b542dc87aadc3bdc7ef70a93 | 十类 180 件，先提交再校准 |
| 校准 | 同上，退出码 1 | Bird、Car 通过，Cube 触发 C2 decisions，其后七类未处理 |
| 开发 | 未执行 | 59 件仅有归档字节、头部及身份预检，无新分数 |

30 个 NPZ 共 182,861,247 字节。大小和 SHA-256 与 008C2 外部索引一致。按 P0 的 train_good、冻结划分及三个历史物件表核对各类角色互斥和顺序，十类各 18 fit、6 calibration、6 development，Dice 的 development 为 5。原包没有独立 ID 字段，视角与 patch 顺序继承原代码和哈希绑定的归档，未通过原图重建。不能排除未登记的同实物重复。旧审计只筛查了 fit 内近重复，正常开发集已被历史研究使用。

所有包数组头与 C 序 FP64 一致。每件 raw 为 12×15×256，standardized 为 12×13×256，diagnostics 为 12×256×38。仅取 T2 和最后十个逐灯距离通道。fit 阶段通过逐灯有限性、非负性与均值回归，最大差 9.54×10⁻⁸ 以内。边界按 16×16 外圈 60 个 patch 和内部 196 个 patch 分列。校准仅前三类运行到回归检查，未封存其逐灯结果。其余校准及开发只有头部和完整性证据，不能宣称全角色逐灯值均已验证。

## 拟合与候选

fit 图为留一 17 参考，后两阶段为 18 参考。每件各视角的 patch 均值跨物件取中位数 μᵥ 和 MAD sᵥ，尺度下限 10⁻⁶。共同中心 u 为各 μᵥ 的中位数，共同尺度 t 为各 log sᵥ 的中位数取指数。历史中心、MAD、尺度、标准图与原始均值复算均一致，历史物件分数最大绝对误差 2.85×10⁻¹⁴ 以内。

C0 原始，C1 共享标准化后还原，C2 逐视角完整校准，C3 只改中心，C4 只改尺度，C5 固定半收缩。C6 分别对中心和对数尺度估计 λ，并预设两个单分量消融。归一化参数的视角均方 Q 和删除一个 fit 物件的 jackknife 变异 V 给出 λ = clip(1 − V/Q, 0, 0.5)，Q ≤ 10⁻¹² 时置零。只删除统计行，未重做匹配。该估计条件于固定 LOO 图，不能解释为独立重建参考库的变异。

| 类别 | 中心 λ | 尺度 λ |
|---|---:|---:|
| Bird、Car、Doll、Ring、Teapot、Tube | 0 | 0 |
| Cube | 0.003524 | 0 |
| Dice | 0.5 | 0.168720 |
| Holder、Motor | 0.5 | 0 |

无 MAD 下限触发。六类 C6 完全退化到 raw，没有类别同时等于两个 0.5。仅 Dice 的尺度收缩非零。正仿射在同视角内理论保序。跨视角仅当原间距超过两点绝对改变量之和时保证保序。虚拟测试覆盖该条件，未测开发集实际翻转率。

## 校准阻塞复核

阈值取每件 3,072 个 patch 的上阶 P99 后按类取最大，物件阈值取每件十二个视角峰值均值的类内最大。均用严格大于。每类 6 件仅提供有限的次序统计，不能保证部署误报率。

[故障回执](../results/score_calibration/blocked.json) 保留物件哈希、12 个峰值与比较结果。Cube 第二件在历史表中恰为物件阈值 28.473657057933043，严格比较为假。本次先取出 T2，再对连续轴求均值，得到 28.473657057933053，高 3 ULP。共同单位下该件为 0.4446332052492041，等于该方法自身阈值，比较为假。原始标准化图逐值相等，patch 判定无差异。

历史程序先保留方法维再沿视角轴求均值。本次另用同一批峰值构成跨步视角轴，前三类 18 个物件的分数全部逐值恢复到原表。差异可由 FP64 归约顺序解释。绝对误差通过 10⁻¹⁰ 数值容差，但失败的是严格决策一致性检查。未更改比较符号、阈值或冻结程序。另行授权整改时，建议先用边界虚拟测试固定与历史一致的归约顺序，再核验原始与共同单位两种严格比较。不得依据本次结果改动 λ 或选择候选。

## 运行、资源与自检

Windows CPU，Anaconda Python 3.12.7、NumPy 1.26.4、psutil 5.9.0。预先固定 seed 42092 的独立索引及 10,000 次整物件权重子流。按协议用 500 次一批的共享权重，原计划 97.5% 校正区间与 95% 描述区间均未运行。仓外 E:/date/task-009b/audit 保留原始抽样文件。校准失败目录保留，不重复启动。

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:PYTHONDONTWRITEBYTECODE='1'
python -B -m unittest discover -s tests/attribution -p test_score_calibration.py
python -B -m tools.attribution.score_calibration audit
python -B -m tools.attribution.score_calibration fit
python -B -m tools.attribution.score_calibration calibration
python -B -m tools.attribution.score_boundary_audit
```

各主命令须使用上表相应提交和未占用的阶段目录。校准报错后仅执行只读定位及其独立脚本。预检 7.84 秒、峰值 44,244,992 字节，拟合 1.95 秒、峰值 90,599,424 字节。各阶段在类及抽样批前后检查 1,800 秒、8 GiB 进程、2 GiB 输出和 5 GiB 磁盘余量。失败校准未导出最终资源快照，未测整机峰值。无新增实验资源下载、安装、网络探测、模型前向、训练、提取、匹配或合成异常。依据为命令、离线限制和输入清单，没有系统级抓包。GitHub 交付除外。

冻结主代码、配置和虚拟测试保持不变。自检包括 Ruff、Git 差异、六份状态文档范围、相对链接与封印 SHA 核对。只提交阻塞证据等待研究审查，未启动 009C 或其他研究。
