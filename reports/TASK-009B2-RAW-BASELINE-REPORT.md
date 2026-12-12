# TASK-009B2 · raw T2 正常风险基线与原生尺度严格回归

**BASELINE_READY，待独立验收。** [授权](https://github.com/xinnan369/anomaly/issues/33) · [冻结协议](../instructions/TASK-009B2.md) · [证据索引](../results/raw_t2_baseline/README.md)

## 正常风险

原生 z 的历史回归逐值通过。raw T2 的两项风险差上界均在预设限额内。开发集此前已见，本次只建立可复核的正常风险对照。

| 十类等权 | R0 原始距离 | R1 历史 z | R0−R1（百分点） | 配对 95% 区间（百分点） | 上界要求 | 结果 |
|---|---:|---:|---:|---:|---:|---|
| patch 超阈率 | 0.40419% | 0.47363% | −0.06944 | [−0.11394, −0.01942] | ≤ +1 | 通过 |
| 物件超阈率 | 10.000% | 11.667% | −1.667 | [−5.000, 0.000] | ≤ +5 | 通过 |

[逐类结果](../results/raw_t2_baseline/risk.csv) · [计数与变化](../results/raw_t2_baseline/counts.csv)

59 个开发物件、708 个视角、181,248 个 patch 中，R0 与 R1 分别有 739 和 865 个 patch 超阈。从 R1 换到 R0，295 个新增、421 个解除。八类 patch 超阈率下降，Motor 持平，Cube 上升 0.304 个百分点（新增 93、解除 37）。物件超阈从 7 件降至 6 件，仅 Doll 解除 1 件。Bird 两者均有 2/6 件超阈。宏结果不能说明每类都受益，物件差的区间也包含零。

风险门槛约束的是相对差的上界。每类仅 6 个校准物件，阈值取样本最大值，不能保证 1% 或 5% 部署误报率。区间只反映固定档案、参考库、尺度及阈值下的正常开发物件重抽波动。没有新计算真实缺陷指标，不能由此推断定位性能或创新性。

## 归档及身份

以 PR #32 的 dded66780fc26f1a20573ea69ffb36cdf1f9ec3c 为父提交。核对 008C2 索引、009B 资产及封印、历史源码、物件表、阻塞回执、原阈值和 P0 账本。正常 NPZ 共 30 份，182,861,247 字节，大小、SHA-256、C 顺序 FP64 数组头和各角色物件顺序均通过。每类 18 个 fit、6 个 calibration、6 个 development（Dice 5 个），总计 180/60/59。冻结物件 ID 互斥，顺序以分组、历史表和逐件回归绑定。NPZ 本身没有独立 ID，不能排除未登记的同一实物。

fit 为 17 个留一参考，校准与开发为 18 个参考。只复核已存尺度。归档 diagnostics 最后十个通道均有限、非负，含空间惩罚的逐灯最小距离均值对 raw T2 的最大绝对误差在三阶段分别为 9.54×10⁻⁸、1.20×10⁻⁷、9.54×10⁻⁸ 以内，均小于 2×10⁻⁶。各阶段 checks 表按类别分列外圈 60 与内部 196 个 patch 的均值。名义坐标不证明跨灯物理配准，未做局部校正。

## 浮点回归与阈值

使用原 FP64 图，保留所有方法维至视角归约完成，再取索引 2。raw 和 z 的字节步长分别为 (368640, 30720, 2048, 8) 和 (319488, 26624, 2048, 8)。峰值张量分别为 (1440, 120, 8) 和 (1248, 104, 8)。

```python
R0_object = raw.max(axis=-1).mean(axis=1)[:, 2]
R1_object = standardized.max(axis=-1).mean(axis=1)[:, 2]
historical_raw_mean = raw.mean(axis=(1, 3))[:, 2]
```

008C2 的历史 raw 列为全部视角和 patch 均值，不能直接当作新物件分数。299 件历史 raw 均值、按旧参数回代的原生 z 图和 z 物件分数均精确一致。开发集 59 件历史 patch 超阈比例和物件布尔判定完全一致。原表未存逐 patch 布尔数组，逐 patch 判定沿用相同的 z、旧阈值和严格大于运算。

[Cube 边界](../results/raw_t2_baseline/cube.json) 的历史峰均值与阈值均为 28.473657057933043，严格大于为假。旧失败路径先切片再求均值得 28.473657057933053，高 3 ULP，判定为真。仅在虚拟反例复现该错误。未调整阈值或比较规则。

仅 R0 使用 60 件校准图新建阈值。每类取 6 件各自 3,072 个 patch 的上阶 P99 最大值及峰均值最大值。R1 直接继承历史阈值，最大值只用作回归断言。两个方法各自 60 件校准物件均无物件超阈。[阈值表](../results/raw_t2_baseline/thresholds.json) 记录来源身份和相等计数。不同单位的数值不可直接比较。

## 重抽和独立自检

原样读取 seed 42092 的 009B 每类权重，核对文件 SHA、uint8 类型、10,000 行、物件维度与每行计数总和。两种方法对同一物件的全部视角和 patch 共用整数次数，每类按原物件数抽样，类间等权。两项均有 10,000 次有效配对，取线性分位数。另从逐件整数计数和原权重重新构造全部抽样与宏区间，最大差 6.94×10⁻¹⁸ 以内。

| 阶段 | 执行前已提交的版本 | 耗时约 | 进程峰值字节 |
|---|---|---:|---:|
| 归档预检与 fit 回归 | 804c61b1eb85b61cd94586cb1b1f2e5fbc7a6850 | 1.59 秒 | 82,104,320 |
| 校准 | f69739f6af662e9740b1abb03d0572e97aba2c0d | 0.61 秒 | 50,774,016 |
| 开发 | 5324931d604eda09d1af87a90f8ab6b878361e8c | 1.30 秒 | 54,792,192 |

Windows CPU，Python 3.13.2、NumPy 2.3.5、psutil 7.2.2。每类和每批 500 次抽样前后均检查阶段时长、进程峰值、输出和余盘。封印记录写入前的快照，表中为写入后末次检查。无资源或回归失败。整机峰值未测。

```powershell
$env:OPENBLAS_NUM_THREADS='4'
$env:PYTHONDONTWRITEBYTECODE='1'
py -3.13 -B -m unittest discover -s tests/attribution -p test_raw_t2.py
py -3.13 -B -m tools.attribution.raw_t2 fit
py -3.13 -B -m tools.attribution.raw_t2 calibration
py -3.13 -B -m tools.attribution.raw_t2 development
```

复算须按表中提交顺序使用干净工作树及未占用的阶段目录。E:/date/task-008c2-st-nrc-verified 与 E:/date/task-009b/audit 只读。E:/date/task-009b2 独立存储，目录存在时拒绝覆盖。8 项虚拟测试、Ruff、文本与外部哈希、相对路径、Git 差异与历史非状态文件检查通过。新增实验资源下载 0 字节，无安装、网络探测、模型训练、前向、特征提取、匹配、合成或官方测试内容读取。依据为离线入口及命令记录，未做网络抓包。

## 历史与停止

[009B 研究验收](https://github.com/xinnan369/anomaly/pull/32#pullrequestreview-6309822644) 为 ACCEPTED_PARTIAL。保留 BLOCKED_C2_REGRESSION 与 STOP_C6_STRUCTURAL_GATE。六类 C6 恒等于 raw，H1 正向最多四类，未执行 H1/H2 或其风险区间。本次没有继续 C6 或另选候选。所有历史 STOP、BLOCKED_ALIGNMENT 与 BLOCKED_INDEPENDENT_CONFIRMATION 不变。若以后另获授权，真实定位比较应以 raw T2 为主要参照，历史 z 为次要参照。未启动 009C、010A 或其他任务。
