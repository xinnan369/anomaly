# TASK-006A · 视角–光照机制与异常可观测性审计

本轮按 2026-12-08 更新后的 Issue #8 执行，以 PR #6 验收提交 `2ae2ae2661ffd5da4306d69babed169cb7851dac` 为精确父提交。预登记提交 `ee29b4b3df5efd5b79bb54e0faf8142f6e2d3a4c`。E6 的 B2 局部敏感性预登记为 `2a0aa533c1f747559dbb53fa66388bec0f756046`。PR #6 保持开放，本轮以其分支为审查基线。旧 PR #7 和 #9 的结果继续作为历史分支。所有正式测试数据均曾进入项目分析，新结果属于探索证据。[启动授权](https://github.com/xinnan369/anomaly/issues/8) · [协议](../instructions/TASK-006A.md) · [结果索引](../results/mechanism_audit/README.md)

## 数据、分布与阈值

固定发布清单 SHA-256 为 `7ac578bf7bef5148edccd318a55a73694eb9d216c87b7f9186a45e112ea27e43`。视角组按物理物件身份组织。十类各 18 个正常 fit、6 个正常阈值校准物件，其余 5–6 个正常开发物件。固定种子 42006 决定划分、条件错配及 10,000 次物件级重采样。P95/P99 按上阶统计量取值。物件级校准只有六件，两个分位数均落到最大值，经验粒度为 1/6。图像和 patch 平铺像素是物件内重复测量。每类开发误报先在物件内汇总后才计算区间。B2/B4/B6 的异常结果仍使用 seed 42；以前的 seed 43/44 文件留档。

E1 与 E5 的双向迁移、子类统计和 zero-shot 对照需要官方可核验的子类映射。发布清单可区分物件、类别、视角、灯位和异常标签。本地固定源码及发布 JSON 中未找到可信的双子类映射。所有子类对照与目标正常拟合上界均保留空值。固定加载器从同一发布清单以 detectable 字段构造 Invariant 子集。本轮按官方筛选作辅助对照。该字段有模型筛选偏差，不作为逐灯可见性真值或候选选择依据。[辅助对照](../results/mechanism_audit/invariant-reference.csv)。固定源码位置为 `a606aa0e1614f23dad70da26430dd66095192141:data/ad_dataset.py`操作者依身份隔离与只读文件核验推进各独立子分析。

## E0–E6 交付矩阵

| 阶段 | 状态 | 可复核输出 |
| --- | --- | --- |
| E0 | 完成数据与预测覆盖，子类字段缺失 | 129,920 个清单文件全部存在且非空。训练缓存 SHA-256、视角顺序和物件身份核验覆盖十类。 |
| E1 | BLOCKED | 可信子类映射缺失，无法建立双向子类划分。 |
| E2 | 完成 | 30 组加性与交互对照，逐类物件配对区间。 |
| E3 | 完成 | 十类、80 个缺陷和 80 个正常对照，逐灯光度代理、掩膜几何和 Invariant 辅助对照。 |
| E4 | 完成 | 50 组 VICAD 设置和 19 组原版官方基线，冻结口径与身份绑定。 |
| E5 | BLOCKED | 子类映射缺失，未形成合规 zero-shot 或目标正常上界。 |
| E6 | 部分完成 | 正常阈值、错配与尺度对照齐备，完成同一批已见缺陷的 B2 局部敏感性。B4 历史预测器拟合范围覆盖本轮正常开发物件，缺少适用的隔离校准。 |

## 预登记假设结论

| 假设 | 结论 | 实际效应和区间 |
| --- | --- | --- |
| A-H1 子类偏移 | 证据不足 | 可信子类映射缺失。 |
| A-H2 条件交互 | 支持小幅正常预测收益 | Block 8 加性与交互 MSE 的类等权平均分别为 0.00166567 与 0.00166090，差约 0.00000477，降幅 0.29%。十类的配对差均为正，各类别描述性区间下界均高于零。Block 4 方向一致，Block 12 的 Doll 区间跨零。 |
| A-H3 少数灯位信号 | 支持稀释现象，光度代理关联证据不足 | 7/80 个缺陷物件只有 1–3 灯局部优势且平均后消失。分层对象级总体 8.75% [3.75%, 15.00%]。亮度差与 B4 响应秩相关为 0.020 [−0.059, 0.098]，78 个非退化配对。 |
| A-H4 正常校准 | 效果不稳定，异常证据不足 | 条件与跨条件汇总的类等权正常对象超阈率分别为 17.0% 与 18.7%，错配为 12.0%。条件方案相对全局方案只在三类降低对象超阈率，没有一类的描述性配对区间下界高于零。条件校准后 B2 在 54/80 个缺陷物件仍有正局部对比，原分数为 55/80。该敏感性核查的候选是 Block 8 B2。B4 缺乏相同物件隔离的等预算复核。 |

区间为 10,000 次物件重采样的描述性 95% 区间。E2 每类独立物件仅 5–6 个。E3 的十类分层总体以类别等权。各类别和层的多重比较没有校正确认性推断。P95/P99 尾部粒度以实际校准物件数为限。[交互对照](../results/mechanism_audit/interaction.csv) · [E3 总体估计](../results/mechanism_audit/observability-overall.json) · [E6 配对表](../results/mechanism_audit/paired-controls.csv)

## 原图对比、稀释与既有方法

E3 每类固定选八个异常物件，逐物件只取一个合格视角并另选一个同类同视角正常物件，使用 160 个物件的十灯原图。原始 ROI 与环带位置固定，RGB 转为亮度和通道差，统计中位数、亮饱和比例及邻域亮度 MAD。条件可观测性以亮度差作为代理；掩膜只表达几何位置。类别内固定取首个合格视角也限制了结果外推。B2/B3/B4 的区域响应、分辨率及背景响应见逐灯证据。

E4 复核五项 VICAD 设置与两个官方基线，重算身份对齐的 O/I-AUROC，AUPRO 引用旧正式表。对 Dinomaly 和 INP-Former 采用实际共同覆盖，Dinomaly/Doll 按原版故障留空。视角误报与漏报诊断使用已见正常测试物件的同视角第 95 百分位，因此属于历史描述性诊断。E6 的正常误报另外使用独立的正常校准物件。缺陷面积、背景误响应、两种残差互补和正负案例均有表格。

## 执行环境与复现

本轮使用 Windows Python 3.13、NumPy/SciPy/Pillow 本地环境和 CPU。新深度网络训练和新增实验资源下载均为零。原始图像、特征、预测和旧检查点只读。逐图、逐视角详细数据及运行证据存于 `E:/date/task-006a-issue8`。各子阶段输出到新目录。十类首次正常缓存分析按类别合计约 448 秒，原图对照每类约 19–25 秒。E6 正常分析为本地统计复跑，用于补充物件配对区间。

```powershell
python -B -u -m tools.attribution.mechanism --manifest D:/vicad-syn/task-002-stage2/dataset/jsons/meta_unsupervised.json --frozen D:/vicad-syn/task-004/run-v2 --output E:/date/task-006a-issue8/normal-paired
python -B -u -m tools.attribution.analyze --manifest D:/vicad-syn/task-002-stage2/dataset/jsons/meta_unsupervised.json --ablation E:/date/task-005/ablation --frozen D:/vicad-syn/task-004/run-v2 --official E:/date/task-005/official-attempts/restart-20261125-071848 --task002 D:/vicad-syn/task-002-stage2 --output E:/date/task-006a-issue8/e4
python -B -u -m tools.attribution.observability --manifest D:/vicad-syn/task-002-stage2/dataset/jsons/meta_unsupervised.json --initial D:/vicad-syn/task-002-stage2/dataset --bird E:/date/task-004-bird --holdout E:/date/task-004-holdout --ablation E:/date/task-005/ablation --output E:/date/task-006a-issue8/e3
python -B -u -m tools.attribution.calibration_cases --manifest D:/vicad-syn/task-002-stage2/dataset/jsons/meta_unsupervised.json --initial D:/vicad-syn/task-002-stage2/dataset --bird E:/date/task-004-bird --holdout E:/date/task-004-holdout --frozen D:/vicad-syn/task-004/run-v2 --cases E:/date/task-006a-issue8/e3/cases.csv --output E:/date/task-006a-issue8/e6
python -B -m tools.attribution.package_mechanism --normal E:/date/task-006a-issue8/normal-paired --e3 E:/date/task-006a-issue8/e3 --e4 E:/date/task-006a-issue8/e4 --ablation E:/date/task-005/ablation --task002 D:/vicad-syn/task-002-stage2 --official E:/date/task-005/official-attempts/restart-20261125-071848 --output E:/date/task-006a-issue8/summary
```

单测使用已有锁定 WSL2 环境，共 86 项通过。四项新增单测覆盖交互项、尺度等价、秩及重采样边界和小掩膜的 patch 面积。

原图库存与 Invariant 辅助对照使用同一固定清单。复跑后可核对已发布的输入和小型输出 SHA-256。

```powershell
python -B -m tools.attribution.inventory --manifest D:/vicad-syn/task-002-stage2/dataset/jsons/meta_unsupervised.json --initial D:/vicad-syn/task-002-stage2/dataset --bird E:/date/task-004-bird --holdout E:/date/task-004-holdout --output E:/date/task-006a-issue8/rgb-inventory.json
python -B -m tools.attribution.invariant_reference --manifest D:/vicad-syn/task-002-stage2/dataset/jsons/meta_unsupervised.json --details E:/date/task-006a-issue8/e3/light-details.csv --output E:/date/task-006a-issue8/invariant-reference.csv
python -B -m tools.attribution.plot_mechanism --bounds E:/date/task-006a-issue8/e3/bounds.csv --output E:/date/task-006a-issue8/observability.pdf
```

提交前检查 131 个相对文档链接与 24 个产物 SHA-256。相比指定父提交，329 个既有非状态文件的 Git 模式与 blob ID 一致，涵盖 TASK-005 的代码、协议、正式指标和证据回执。`git diff --check` 通过。
