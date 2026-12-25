# TASK-024 · SCI 英文初稿与可追溯实验总结

[阅读 13 页英文稿](../paper/task024/main.pdf) · [中文审阅/构建说明](../paper/task024/README.md) · [证据索引](../results/task024/README.md) · [逐段论断与数表](../results/task024/claim-ledger.tsv) · [原指令 #75](https://github.com/xinnan369/anomaly/issues/75)

**执行结论：五项均已有可审交付，C 的两种作者基线无同口径分数；提交草稿供审阅，不代表项目负责人验收、论文投稿或算法上线。继续保留 P。** 本轮未训练、推理、重开测试、下载权重或数据集、重跑计时、向期刊发送资料或占用 GPU。文献核验只读出版社、会议或 DOI 元数据。

## 1. 论文能主张多强

相机、灯数不变，在每灯四个半 patch 偏移中均匀预算只取两个。正常件留一得到同灯同相位近邻标量分数；以灯间交互项差的经验均方选最小成本完美匹配，给一对灯分配相反的 OD/HV 方向。查询只输入所选相位，逐图逆对齐再等权平均。完整四相位只是参照，不是标签或 AP 上界。近邻文献已使用平移、逆对齐和平均，本稿不声称这些操作首创。

| 固定证据（十类等权） | C−同预算 B，pp | C−完整采样，pp | 独立性／解释 |
|---|---:|---:|---|
| 十灯 ViT-B/H，699 件 | +0.3295 | +0.0004 | 历史已见群体，8/10 类同预算正向 |
| 十灯 ViT-S/H，同 699 件 | +0.3071 | −0.0328 | 事后重评，不追认原 #71 |
| 十灯 ViT-S/N，同批预测 | +0.3524 | −0.0268 | 相对 B40 的 97.5% 区间 [−0.0526,−0.0017]，确实略低 |
| 六灯 Eyecandies 合成快照，500 件 | +0.3018 | −0.0413 | 原 7/10 类封存评分；同快照事后补 3 类至 10/10 |

各行同预算标准分别满足；比较完整采样的校正下界分别高于既定 −0.20 pp，**非劣不是等价**。普通和各自校正区间均见英文表 1。H/N 的配对差中差区间跨零，不证明两口径等价；H 下为空的 68 件异常物件在 N 下均有前景。ViT-S/N 不可与 ViT-B/H 比较骨干交互。六灯域内重新拟合且 8 个镜像包未独立证实作者字节一致；不可称四次独立盲测。

正常 fit 的十灯预期误差比 0.76451；固定分配的已见十灯 C20/R20 像素 MSE 比 0.76723，但 AP 仅 +0.00901 pp，普通 95% 区间跨零。六灯正常 fit 的预期比为 0.970222；测试快照实际 MSE 比 1.000701，跨 1。Holder、低 AP 类与失败案例如实保留。ViT-S 的正常背景 FPR 0.2380% 并不等于逐件：200 件正常件中有 177 件至少一个像素报警。不能得出最佳部署或 C 优于 R 的一般性结论。

## 2. 各轨审计与未决项

- **文献：** 25 篇正式来源，19 篇发表于 2024–2026；53 条检索记录、25 项引文论断和 14 行近邻差异。正式期刊、会议、工作坊等分别标明，不把预印本当正式论文；基准/论文中给的 AP、时延不拿来补表。[核验](../results/task024/literature/README.md)
- **效率：** 原 #69/V3 的 59 件正常开发样本 × 5 法 × 5 次 = 1,475 条；每件取五次中位数后按类等权。C20 33.248922、B40 58.111154 秒/件，节省 **42.783924%**（类内整件配对重抽 10,000，seed 420211，95% [42.290331%, 43.304867%]），**1.747761 倍**。189 项与历史统计对比最大差 2.14×10⁻¹⁴ 以内，50 个 bank 绑定按记录核对。V1/V2 的一致性失败保留，正式计时仅 V3；不外推到 S/六灯，未测的从零摊销 NA。[逐类/中位数/P95/删类/离线成本](../results/task024/efficiency/README.md)
- **外部基线：** 同一 H 掩膜、共同九类 629 件/7,548 视角，类宏 Pixel AP 分别为原生 Dinomaly 5.49321%、INP-Former 6.75283%、ViT-B/P 15.18128%、C20 15.35722%。原生 Dinomaly 的 Doll 失败，稳定版仅作为单独条件；Doll 上 INP 与稳定版 Dinomaly 均超过 P/C20。核对 170 个覆盖单元、58 个数值及 3 个支持集；绝非相同训练/灯数/预算。PatchCore 与 AnomalyDINO 均无合规封存的同口径预测，NA 不填零。缺失必要作者接桥、依赖/资产验证、正常处理与盲化预测；后续如单独授权，可按[清单与成本条件](../results/task024/baselines/future-cost.csv)执行，未测工时 NA。[公平性与失败](../results/task024/baselines/README.md)
- **图表：** 6 对可编辑 SVG/矢量 PDF、7 个图轨生成的 LaTeX 表片段，另有 C 的共有基线表和正文的双区间表。图按 4 个证据块、40 个类别效应记录真实数据；工业逐类无可核 CI 的用点表示，不补造区间；示意图不冒充真实预测热图。[生成与去敏](../results/task024/D/README.md)
- **稿件：** 可移植 LaTeX、25 个引用一致、完整正文、附录、审阅指南。本地用现有 MiKTeX 编译四步，页核验和数字校验见[终检](../results/task024/paper-qa.json)。英文稿未虚填作者、单位、基金或利益声明。

## 3. 固定源与复核边界

工作树起点精确为已验收的 `b8913c5bb90ddf9ed7316e0b21284f7ec98eebe9`；创建时 GitHub 父线相同。另三条分支只读固定 `0b91d494c0e6650ba6dbfa3052956c8b243b1ac6`（#69）、`9042682c27b6e0fce9fdf0e72800c95d8fbc0b48`（#72）、`745da52a80cea4a2d1d028ea50618bdfcef188e7`（#73/#74），未合并或改写。提交至 `research/task-024-paper`，目标父线 `research/task-020-pairing-attribution`。按固定公开来源抽取，记录[每源 SHA、路径与授权](../results/task024/manuscript-sources.csv)。公开小表可核对差值、均值、置信区间和列出处，**不能从小表重新还原所有像素 AP**。作为论文证据整合工作，没有新算法参数、模型随机种子或真实推理结果；历史种子均见论文附录。

在已有依赖上（仓库根）：
```sh
python -B results/task024/literature/validate_literature.py
python -B -m unittest discover -s tests/task024 -p test_efficiency_recomputation.py -v
python -B results/task024/baselines/audit_baselines.py --check
python -B -m unittest discover -s results/task024/baselines -p test_audit_baselines.py -v
python -B tools/task024/check_figures.py
python -B tools/task024/verify_paper.py --manifest .
```
复算原 V3 使用已经包含该固定提交的本地 Git 历史：`python -B tools/task024/recompute_efficiency.py --repo V3_CHECKOUT --out OUT_DIR`。无需 GPU、无需访问原照片。论文构建单独见审阅说明；顶层 SHA 包含已发布 PDF，建议在另一副本构建后比较文本/数值，避免不同字体或元数据误改正式清单。审阅边界、未决的真实基线和声明占位应随今后稿件保留，直到获得相应证据或作者确认。

另有[独立科学与逐页预审记录](../results/task024/independent-review.md)：审阅人未调用 A–D 的验证函数，直接复算计时与统计及核对整稿；仍不代替负责人验收。
