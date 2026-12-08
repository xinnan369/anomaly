# TASK-006B-LRI · 跨灯残差协方差的最小证伪

本试验源自 2026-12-08 的 Issue #11，建立于 TASK-006A 获验收提交 `13ebd24ad9ed658fe4ce9a4febacf2339c0500be`。旧 PR #7 和 #9 继续作为历史分支。预登记根提交为 `3292ae39184e1ee75fe5a918b91765647609a6ad`，在任何计算前于 `5f2f3ad53aacd1c19fdadfec64a22af55bdb2ce6` 登记三组 seed 42007 产生的无固定点灯位排列。[任务授权](https://github.com/xinnan369/anomaly/issues/11) · [冻结协议](../instructions/TASK-006B-LRI.md) · [结果索引](../results/lri_mechanism/README.md)

TASK-006A 的有限例外验收包括子类映射缺失与 E6 部分交付。同一稀释事件在缺陷 ROI 为 7/80、正常伪 ROI 为 14/80，配对差 −8.75 个百分点，描述性区间跨零。Block 8 交互模型的正常 MSE 仅降 0.2863%，标量条件校准结果不稳定。本轮将有方向联合响应作为可证伪假设。[006A 验收](https://github.com/xinnan369/anomaly/pull/10#pullrequestreview-6239994473)

## 数据、能量和比较口径

十类共享同一冻结物件划分规则，共 180 个 fit、60 个校准与 59 个开发正常物件，各类独立拟合。特征缓存路径顺序和实际 SHA-256 逐类核对。拟合距离用 17 个其他正常物件，校准与开发用 18 个 fit 物件；两种参考数量的差异可能使训练内外分数尺度略变，独立校准承担最终阈值。主层 Block 8，固定 Block 4/12 敏感性。准确区分数学共模和正常共模代理：特征归一化前的相同灯位偏移在 Helmert 投影中抵消。施加 fit 共模扰动后的 L2 归一化仍可能留下差异响应。使用同视角、同 patch 的跨灯残差，分析单位为完整物理物件。

C0/C1/C2 分别是单层正常原型的十灯平均、最大和 top-2。C3/C4/C5 为单位、对角和完整差异协方差，均在同一 Helmert 坐标、公共中心和 trace 尺度下评分。C0+C3、C0+C4、C6 使用相同稳健标准化和 max 联合。C7 的三组错配使用各自正常标尺和阈值。对象误报阈值来自六件正常校准物件的最大分数。其 P95/P99 均落到最大值，经验粒度 1/6。定位召回以每场景背景 patch 排名预算 1% 作描述性比较。历史多层 B2/B4/B6 的正式结果见 TASK-005。[历史结果](../results/comprehensive_evaluation/README.md)

每件开发物件以两个固定视角、可复现的 2×2 ROI 和 1/2/4/10 灯嵌套集合做合成干预。两档幅度、共享／独立切方向以及固定每灯／固定总能量全部留档。正常控制包括 fit 成对变化的共模、差异与单灯正常替换。L2 归一化前目标能量和实际能量逐场景保存。冻结 RGB 探针使用每类两个正常开发物件的 000 视角，覆盖 TASK-004 逆纹理与亮度变换。RGB 响应成本按实际运行记录，辅助分数是单视角局部结果。

## Block 8 主结果与门槛

四个 patch 的合成 ROI 评估先按物件聚合，各类等权。六个正常校准物件与 5–6 个正常开发物件的样本量限制了误报区间。表中变化单位均为百分点。区间为 seed 42007 的 10,000 次分层物件配对 bootstrap，属于描述性区间。

| 主对照 | ROI AP 变化 | 描述性 95% 区间 | 正方向类别 |
| --- | ---: | ---: | ---: |
| C5 完整减 C4 对角 | +0.077 | [−0.074, +0.220] | 8/10 |
| C6 完整联合减 C0+C4 对角联合 | −0.126 | [−0.264, −0.005] | 3/10 |
| C6 减 C0+C3 单位联合 | −0.285 | [−0.615, −0.026] | 3/10 |
| C6 减 C0 正常原型均值 | −0.343 | [−0.788, +0.058] | 4/10 |
| C6 减 C1 最大灯分数 | −0.353 | [−0.653, −0.049] | 4/10 |
| C6 减 C2 top-2 | −0.454 | [−0.873, −0.078] | 4/10 |

**完整协方差研发门槛未通过。** 两项主要 AP 对照均低于 +2 个百分点的门槛。在 1% 背景排名预算下，召回变化分别为 −0.073 与 −0.229 个百分点。C6 与对角联合的正常物件超阈率分别为 15.67% 与 14.33%，差 +1.33 个百分点，配对区间 [−5.67, +8.00] 无法排除超过 +5 个百分点的退化。三组错配联合的主 AP 均高于 C6，匹配关系的预期优势未出现。十灯总能量组的两项差值为 −0.014 与 −0.152 个百分点，通过预登记保留边界。

在主场景中，C0/C4/C5/C6 的单视角峰值分别有 36/24/18/12 次改变，但整物件最大值始终由未受影响的正常响应维持。配对排序与物件 ROC-AUC 均为 0.5，工程阈值检测率与相应正常误报率相同。本轮合成数据能区分局部定位行为，物件最大值在这些局部强度下缺少判别信号。

120 个视角统计的完整收缩协方差条件数中位数为 2.63，有效秩中位数 7.23，非对角能量占比中位数 24.84%。存在可测的跨灯二阶结构，但主要比较未显示达到门槛的异常定位收益。归一化后实际合成能量与目标能量之比的中位数为 0.992，范围 0.957–0.999。正常共模、差异与单灯替换均保留分数和超阈变化；绝对跨方法分数尺度仅用于各方法内部比较。[配对效应](../results/lri_mechanism/block-8/main-effects.csv) · [逐场景及正常控制](../results/lri_mechanism/block-8/scenario-effects.csv) · [数值与门槛](../results/lri_mechanism/block-8/receipt.json)

## 固定敏感性与研发结论

| 特征层 | C5 减 C4 的主 AP 差（百分点） | C6 减 C0+C4 的主 AP 差（百分点） |
| --- | ---: | ---: |
| Block 4 | −0.111 [−0.373, +0.115] | −0.024 [−0.183, +0.123] |
| Block 8 | +0.077 [−0.074, +0.220] | −0.126 [−0.264, −0.005] |
| Block 12 | +0.091 [−0.087, +0.266] | +0.287 [+0.055, +0.559] |

Block 12 的联合分支在合成数据上出现小幅正效应，完整协方差单支仍缺少超过对角方案的稳定证据。三个层都未达到原定门槛。各层的收缩 0.25/0.75、单位协方差、灯轴估计、均值/max/top-2、三组错配和正常干预结果全量留档。对角对照依赖预先固定的 Helmert 基。类内只有 5–6 个开发物件，区间未经多重比较校正。按冻结规则，停止将完整协方差作为核心创新推进，保留这组可复现的合成机制结果。[结果索引](../results/lri_mechanism/README.md)

## RGB 辅助对照

十类各两个正常开发物件，采用固定逆纹理和亮度变换。C5 相对 C4 的 ROI AP 在单灯弱纹理、四灯强纹理及十灯强纹理分别为 0.6161 对 0.5783、0.9297 对 0.9095、0.3084 对 0.3429。C6 在十灯强纹理为 0.8510，C0+C4 为 0.8550。单灯亮度变化后，C5 与 C6 均有 14/20 个物件的单视角峰值上升。该辅助对照使用少量合成纹理和光度输入，峰值上升统计按单视角记录。RTX 3090 冻结前向实际耗时 71.73 秒，进程内峰值 CUDA allocated 为 499,680,256 字节。[逐案例结果](../results/lri_mechanism/block-8/rgb.csv)

## 复现与资源

使用 Windows Python 3.13.2、NumPy 2.3.5 与 SciPy 1.17.1 计算正常缓存和统计。RGB 冻结前向在现有 WSL2 环境使用 RTX 3090。新网络训练、官方异常测试重新评分和实验资源下载均为零。大数组、校验回执及逐场景原始结果在 `E:/date/task-006b-lri`。重跑时使用新输出目录。三层各有 61,950 条评分记录，独立开发物件仍为 59。各层十类 CPU 耗时合计约 11.0–11.2 分钟，部分层并行执行。正常统计算法的进程峰值工作集约 2.90 GB。

```powershell
$env:OPENBLAS_NUM_THREADS='2'
python -B -u -m tools.attribution.lri --manifest D:/vicad-syn/task-002-stage2/dataset/jsons/meta_unsupervised.json --frozen D:/vicad-syn/task-004/run-v2 --category Car --view-smoke --output E:/date/task-006b-lri/smoke
python -B -u -m tools.attribution.lri --manifest D:/vicad-syn/task-002-stage2/dataset/jsons/meta_unsupervised.json --frozen D:/vicad-syn/task-004/run-v2 --output E:/date/task-006b-lri/main
python -B -u -m tools.attribution.lri --manifest D:/vicad-syn/task-002-stage2/dataset/jsons/meta_unsupervised.json --frozen D:/vicad-syn/task-004/run-v2 --layer 4 --output E:/date/task-006b-lri/layer-4
python -B -u -m tools.attribution.lri --manifest D:/vicad-syn/task-002-stage2/dataset/jsons/meta_unsupervised.json --frozen D:/vicad-syn/task-004/run-v2 --layer 12 --output E:/date/task-006b-lri/layer-12
wsl -d Ubuntu-22.04 --exec env HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 /home/xinnan/.local/venvs/vicad-task-002-stage2/bin/python -B -u -m tools.attribution.lri_rgb --manifest /mnt/d/vicad-syn/task-002-stage2/dataset/jsons/meta_unsupervised.json --initial /mnt/d/vicad-syn/task-002-stage2/dataset --bird /mnt/e/date/task-004-bird --holdout /mnt/e/date/task-004-holdout --weight /mnt/d/vicad-syn/task-002-stage2/inputs/weights/dinov2_vitb14_reg4_pretrain.pth --upstream /mnt/d/vicad-syn/task-002-stage2/inputs/upstream --output /mnt/e/date/task-006b-lri/rgb
python -B -u -m tools.attribution.lri --manifest D:/vicad-syn/task-002-stage2/dataset/jsons/meta_unsupervised.json --frozen D:/vicad-syn/task-004/run-v2 --rgb-only --rgb E:/date/task-006b-lri/rgb --output E:/date/task-006b-lri/rgb-scores
```

汇总和验证使用以下命令。主层读取 RGB 回执补充辅助证据。

```powershell
python -B -m tools.attribution.lri_summary --runs E:/date/task-006b-lri/main --rgb-scores E:/date/task-006b-lri/rgb-scores --rgb-input E:/date/task-006b-lri/rgb --output E:/date/task-006b-lri/summary-8
python -B -m tools.attribution.lri_summary --runs E:/date/task-006b-lri/layer-4 --output E:/date/task-006b-lri/summary-4
python -B -m tools.attribution.lri_summary --runs E:/date/task-006b-lri/layer-12 --output E:/date/task-006b-lri/summary-12
python -B -m tools.attribution.lri_plot --effects E:/date/task-006b-lri/summary-8/main-effects.csv --output E:/date/task-006b-lri/main-effects.pdf
```

已有 WSL2 环境运行 90 项单测。数学检查覆盖 Helmert 共模抵消、同步重命名的分数等价、对角情形等价、正定性、有限性、背景预算与同分、种子生成的错配排列。[单测日志](../results/lri_mechanism/tests.log) · [小批真实缓存检查](../results/lri_mechanism/smoke.json)

Git 差异检查、146 个 Markdown 相对链接、25 个发布证据 SHA-256 和新增文件大小检查通过。与指定父提交相比，369 个既有文件的 Git 模式与 blob ID 相同，包括 TASK-005 与 TASK-006A 的实验代码、协议、数据哈希和指标。变更的既有路径均为项目状态文档。
