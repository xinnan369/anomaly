# TASK-025D | SCI manuscript integration and verification

Owner instruction: https://github.com/xinnan369/anomaly/issues/81, issued 2027-01-01T03:11:52Z, captured unchanged below. Scope is manuscript preparation and auditing of public, previously frozen aggregates only. No new experimental resources, GPU, rescoring, tuning, timing, private releases, merge or journal submission. The current task supersedes only prior wait states.

## 任务目标

**现在启动 TASK-025D，直接完成整稿、复核、报告和草稿 PR。** #79 / #80 的 TASK-025C 已通过交付验收，六灯主实验的同预算优效和相对完整采样非劣两项目标均未达到。将此结论登记到验收日志，保留历史记录。此次只整合已有证据，不新增算法、训练、调参、真实数据评分或计时实验。

交付一份作者可以逐页审阅的完整英文期刊稿。全文回答三个问题：在固定编码预算下怎样选择互补相位？节约了多少实测成本，定位表现如何？跨成像系统后，逼近完整采样的误差、定位 AP 和工件误报如何变化？

### 工作起点

先读 `AGENTS.md`、`instructions/CURRENT_TASK.md`。本 Issue 更新其中关于等待验收和暂缓 025D 的状态。以 #80 验收提交 `3586cfe34104afc1ec4cf14dc6c4100202cc1ddb` 为父，新建 `research/task-025d-paper-integration`，草稿 PR 目标为 `research/task-025c-csem-transfer`。先保存 `instructions/TASK-025D.md`，登记范围和来源。固定提交只读引用，记录路径、版本和 SHA-256，不合并或改写兄弟分支。

- 论文底稿取 #76 **R2** `be17f60d58e6a538face2642e3ed8cfa5f283b1e` 的[英文稿及源文件](https://github.com/xinnan369/anomaly/tree/be17f60d58e6a538face2642e3ed8cfa5f283b1e/paper/task024)和[证据索引](https://github.com/xinnan369/anomaly/tree/be17f60d58e6a538face2642e3ed8cfa5f283b1e/results/task024)。PR 摘要仍指向 R1。沿用 R2 的 40 篇文献、图表和证据链，按需提取合规文件到新目录。若另有已授权的更新润色稿，先对照并保留有效修改，私有内容留在原授权范围。
- 工件报警取 #78 `dbbbf2ada8b6b706f3e0129a3acf259b1fff350e` 的[联合报告](https://github.com/xinnan369/anomaly/blob/dbbbf2ada8b6b706f3e0129a3acf259b1fff350e/reports/TASK-025-SUMMARY.md)及其逐类聚合表。真实外部探索取 #80 的[报告](https://github.com/xinnan369/anomaly/blob/3586cfe34104afc1ec4cf14dc6c4100202cc1ddb/reports/TASK-025C-CSEM-TRANSFER.md)和[公开聚合结果](https://github.com/xinnan369/anomaly/tree/3586cfe34104afc1ec4cf14dc6c4100202cc1ddb/results/task025c/real)。优先按固定源表复算，以下舍入值用于交叉检查。

## 可并行工作

### A · 全文、方法与理论

- 从标题、摘要、引言到结论统一主线，保留预算约束下的多光照互补相位采样。交代 O/H/V/D、有效边界、同灯同相位正常匹配、逆对齐、OD/HV 互补分配、正常件留一拟合及实际选取的 2L 个分数图。核对公式、伪代码和最终实现，去除早期残差拼接表述。
- 从交互项 W=(O−H−V+D)/4 推导相对 Full 的误差及匹配目标，写明随机方向、期望和固定一次部署的区别。区分正常拟合 Q、测试 MSE、像素排序 AP 和报警风险。用 C 对 R 解释正常拟合配对的增量，用 C 对 B 评价同预算整体方案。保留参照 P。
- 语言简洁连贯，正文先给结果、再解释原因和适用条件，方法沿革集中放补充材料。核对现有引文与论断，补齐 CSEM-MISD 数据集和必要的方法来源，优先近三年高质量正式论文，保留必要的原始出处。对照出版方或 DOI，避免堆引、重复和虚构。未确认的作者、单位、基金等留待作者填写。

### B · 结果、图表与研究结论

- 在同一张主结果表中分区列出 M²AD ViT-B/H、ViT-S/H、ViT-S/N、Eyecandies 和 CSEM-MISD。对齐同预算 B、C 和 4L 完整采样的名称、分母、Pixel AP、两项差值、原协议区间与判定。历史四行 C−B 约为 +0.3295、+0.3071、+0.3524、+0.3018 pp。标明 H/N 共用预测、合成快照事后补评与真实外部探索的区别，不合并计算跨域胜率或总体显著性。保留原基线缺项、反向类别和掩膜敏感性。
- CSEM-MISD 唯一主分析为固定六灯首组，gear、screw 各 19 正常及 19 缺陷件，两类等权。B12/C12/Full24 宏 AP 分别为 6.41422% / 6.32486% / 6.47401%。C−B 为 −0.08936 pp，校正 97.5% CI [−0.57633, +0.10117]，正向 0/2。C−Full 为 −0.14915 pp，校正区间 [−0.57724, −0.00615]，下界低于 −0.20 pp 非劣界。两项判定写入正文，摘要和结论同步反映外部结果。
- 以 Full 为参照，六灯首组像素 MSE(C)/MSE(B)≈0.4434、MSE(C)/MSE(R)≈0.9780，C−R AP≈−0.01046 pp。说明两种参照及误差降低与 AP 的关系。新增可复现的矢量图，展示全部 9 个预定灯组的配对差和方向敏感性，突出六灯首组。轮转共享工件，仅作描述，保留所有方向，不择优替换。
- 单列工件级报警。M²AD ViT-S C20 的 D0→D3 在 R95 的 FPR 为 34%→47%，配对差 +13 pp，95% CI [+8,+21]。CSEM-MISD C12 两规则在各自 R95 点的误报数均为 gear 10/19、screw 6/19。保留 D0，D3 仅作对照。区分像素误报、微区命中和整件报警，写清校准样本量与测试曲线用途。A3 独立校准缺口如实保留。
- 沿用 #69 V3 实测边界，约 42.78% 节时对应 M²AD ViT-B 的 C20 对完整 B40。另列同预算 B20、正常库成本和尾延迟。外部六灯 12 对 24 为逻辑编码量，实际复用计算单列。区分实测时延、编码次数、参考库字节和显存。

### C · 证据核对与成稿验收

- 从公开原始聚合表独立复算主表宏均值、配对点差、误差比、报警计数和图中数值。按来源核对普通与校正区间、方向、单位、分母及判定。逐件数据受限时注明区间来自原复算回执。给出正文关键数值到提交、文件、列和公式的对应表。发现冲突时记录差异并继续完成其他部分。
- 全文交叉核对摘要、结果表、图注、讨论、结论及补充材料。编译并逐页检查最终 PDF，修复缺图、越界、引用、公式和表格可读性问题。核对所有图表在整稿目录可重建，核验最终文件清单与摘要。区分本轮实际复核及历史回执。

## 一次性交付与停止条件

- [ ] `paper/task025d/` 提交仅含可公开内容的完整英文稿 `main.tex`、`main.pdf`、`references.bib`、图表、补充材料、构建命令及中文审阅说明。保留 R2 原稿。中文说明列出核心修改、结论变化及作者待确认项。
- [ ] `results/task025d/` 提交证据索引、论断对应表、复算结果、文献核验、PDF 检查记录及 SHA-256 清单。配套生成和核验脚本、测试放入 `tools/`、`tests/`。在 `reports/TASK-025D-PAPER.md` 报告实际命令、版本、参数、测试结果和缺口，不适用项注明。遵守仓库下载审批及既有公开范围，禁止上传原图、私有图版或稿件、掩膜、逐件预测、权重、密钥和私有路径。
- [ ] 同步 `README.md`、`reports/README.md`、`instructions/CURRENT_TASK.md`、`docs/RESEARCH_PROGRESS.md`、`docs/RESEARCH_DECISIONS.md`、`docs/ACCEPTANCE_LOG.md`。登记 025C 交付验收通过、两项目标未达，025D 自检后待独立验收。
- [ ] 推送同一任务分支，开一个关联本 Issue 的草稿 PR，置顶最终 PDF、中文报告与核验入口，给出提交 SHA、完成情况和未决项。完成后等待独立验收，不合并、不投稿、不另启任务。
