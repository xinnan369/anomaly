# TASK-025 · 工件级报警与独立真实多光照验证准备

[负责人授权 #77](https://github.com/xinnan369/anomaly/issues/77) · [冻结协议](../instructions/TASK-025.md) · [联合草稿 PR #78](https://github.com/xinnan369/anomaly/pull/78) · 2026-12-27

## 联合裁决：已完成交付自检，待负责人独立验收；不晋级，不替代 P

A1/A2 完整执行，A3 独立工件校准不可用；B 公开证据调研和实施草案完成，**暂无可直接支持完整确认性验证的数据**。科研阴性不等于工程交付失败，缺口不伪造。025A 使用原见队列的新事后规则，仅作探索；025B 没有取得或评分新外域数据。保持原互补采样、定位指标与参照 P。没有训练、模型推理、数据/权重/依赖下载、历史评分入口重跑或 GPU 调用；没有开启 025C/025D、联系作者、申请账号、合并或投稿。

| 分支 | 交付与科学结论 | 证据 |
|---|---|---|
|025A | 699 件、10 类、60/60 FP32 预测文件、H/N 双掩膜完整；主比较 D3−D0 的 FPR@95% Recall **+13.0 pp [ +8.0, +21.0 ]**，方向不利；四项微小缺陷差均跨零；A3 不可用。 | [A 报告](TASK-025A-OBJECT-ALARM.md) · [正式配对区间](../results/task025/a/paired_ci.csv) · [协调独立复核](../results/task025/a/coordinator-review.md) |
|025B | 11 个候选、22 个一手出处记录；直接可用 0、需核实或适配 5、排除 6。CSEM-MISD 齿轮/螺钉最适合小规模探索，MV-AD2025 备选；低误报、批次、灯号和下载条件限制明确。 | [B 报告](TASK-025B-REAL-MULTILIGHT.md) · [候选矩阵](../results/task025/b/candidate-matrix.tsv) · [协调复核](../results/task025/b/coordinator-review.md) |

## A · 关键判定与边界

固定原阈值 D0>1 的 C20 正常工件报警 177/200（88.5%），正常像素报警 286615/120422400（0.238008%）；单位不可混用。新比较按类独立取召回≥95% 的曲线点，不是预先独立校准好的部署门槛。C20 D0 68/200（34%）至 D3 94/200（47%），实际宏召回 95.99% 至 96.39%（479/499 至481/499）。Motor 因零分并列全选从2/20 至20/20，保留全部类别。主差 6 类升、2 类降、2 类不变；10,000次分层整件配对的普通95%区间完全为正，不支持降警。N 为微小区域主口径、H 为敏感性；N仅微小件差 +0.158 pp [−0.889,+1.041]，N双门槛同视角微区命中 +0.405 pp [−0.541,+1.109]。H结果同样跨零，全部抽样未定义0次。没有非劣证明，不换原参照 P。

A3 原正常校准回执只存逐类汇总与像素阈值，正常60件独立逐件分数/图已无留存，不能反造或从测试件校准。记录缺口并继续完整 A1/A2。未来如找到合规封存材料，时间顺序、已见性及新授权另行登记。

复核：冻结 12/12 合成边界测试；240个 AUROC/AP/R95、480个 FPR 上限点、5个完整配对区间独立复算通过；协调方另一套直接秩统计代码独立读取十类私有聚合前缓存，五差与区间、分母相同。只提交按类和方法汇总，不提交逐件缓存、私有路径、标签、原分数、原图、掩膜或密钥。软件入口 [tools/task025a/README.md](../tools/task025a/README.md)，[独立数值回执](../results/task025/a/independent_check.json)，[协调脚本](../results/task025/a/coordinator-check.py)。

## B · 外部验证进入条件

[CSEM-MISD v0.2.0](https://zenodo.org/records/7410513) 为真实固定相机、108 个独立照明帧、人工标注；两候选类各35正常和35缺陷，原测试每类19正常+19缺陷。两包约13.4 GB，CC BY-NC-ND 4.0，方位角并未精确标定，几何/身份/批次与合规下载条件必须先核。19个正常件若零误报，单侧95%精确上界14.59%，即使合并为38件也仅7.58%，不能宣称逐类1%/5%误报。MV-AD2025 公布每面4灯的磁芯、电感，但还不能证齐套原始灯帧、实物和批次映射、体积与许可适用条件；禁止从表中文件数推断独立工件数。其余三个条件候选各有严重输入或标注缺口；排除多视角代替灯、变光域代替灯栈、M²AD重复来源、Eyecandies合成来源。证据位置 [一手来源](../results/task025/b/primary-sources.tsv)。

025C 仅草案：固定新域正常参考拟合，同灯同件同视角；A/B/R/C/Full 等价编码预算 L/2L/2L/2L/4L，预登记同预算 AP 增益 +0.20 pp、完整采样非劣界 −0.20 pp，配对区间、误差比及工件级指标。若没有合规独立灯栈，设计 3–5 产品 4/6/8 灯前瞻采集与批次隔离、微小缺陷双人标注。零 FP 条件下单一声明证明单侧95%上界≤1%需299件独立正常测试件；四类同时声明则每类437件（Bonferroni）。计划和数量不是实际采集或功效结果。[迁移方案](../results/task025/b/transfer-protocol.md) · [采集与样本量](../results/task025/b/collection-and-power.md) · [算式复现](../results/task025/b/check-design.cjs)。

## 来源、执行轨迹及复核状态

- 工作起点 b8913c5bb90ddf9ed7316e0b21284f7ec98eebe9，目标 research/task-020-pairing-attribution，核验 identical、ahead/behind=0。公共协议冻结 43b4fde6f3690cf7c84820501620e1836c46a3e9；原 #73/#74 历史锚点 745da52a80cea4a2d1d028ea50618bdfcef188e7、#72 9042682c27b6e0fce9fdf0e72800c95d8fbc0b48、#76 be17f60d58e6a538face2642e3ed8cfa5f283b1e 均只读引用。
- A 独立分支首先 [评分协议冻结 c55a923](https://github.com/xinnan369/anomaly/commit/c55a9231dc6894472d88d3871d614859cf6bb27f)，然后 [A3 预测试 gate b421a75](https://github.com/xinnan369/anomaly/commit/b421a7573513c665e3c08d979f4e936b286ac07d)，最后 [聚合交付 66be40f](https://github.com/xinnan369/anomaly/commit/66be40fbe4d26b48e454edf871f290c85340c1e5)。B 独立分支 [ebe97fa](https://github.com/xinnan369/anomaly/commit/ebe97fa28a07d95ea1e76ff9f2e323e74895f301)。两路独立提交，由协调方按固定源 blob 集成，再独立审阅，公共索引仅更新在联合分支。
- A 运行环境和行数摘要 [run receipt](../results/task025/a/run_receipt.json)；B 公开检索日期、查询式与限制 [search log](../results/task025/b/search-log.md)；B 算式为设计计算，随机种子不适用。A 运行 CPU，仅新评分统计；B 无实验运行。
- 独立验收状态：**READY_FOR_INDEPENDENT_REVIEW / A3 UNAVAILABLE / B NO_DIRECT_CONFIRMATORY_DATA**。交付与科学结果分开。原始证据和旧分支保持不变；新域方案另待独立批准，PR #78 不合并。

