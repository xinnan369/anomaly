# 作者审阅说明：多光照互补相位采样

首先打开 [完整英文稿 PDF](main.pdf)。[LaTeX 主文件](main.tex) 可和 [BibTeX 文献库](references.bib)一起修改。正文依次讨论为什么要省编码、怎样选相位、怎样评价、何处有效、何处失效；附录保留实验口径及失败沿革。本稿未投稿，作者、单位、基金、利益冲突、贡献声明和正式数据声明待作者确认。

## 建议先看三处

1. **Methods / Fig. 1。** 查 O/H/V/D 数字偏移、有效边界、同灯同相位正常库匹配、OD/HV 互补性以及正常留一拟合。最终查询仅平均选中的标量分数；不是早期的残差拼接算法。匹配优化的是固定预算下对完整分数图的逼近误差，不是直接优化 AP。
2. **Results / Table 1。** 同预算 C−B 的十类等权 AP 差为 +0.3295、+0.3071、+0.3524、+0.3018 个百分点。前两套工业骨干在同一已见数据上；ViT-S H/N 甚至是相同预测。Eyecandies 是事后补全的六灯合成快照。四行不能写成四次独立盲测。工业 ViT-S/N 的 C20−B40 略低且校正区间完全为负，仍满足预定 −0.20 pp 非劣界，不是等效。
3. **风险与对照。** ViT-S 正常背景 FPR 0.2380% 并不等于整件误报率：200 件正常物件中 177 件至少一像素触发。唯一可提的实测提速是 ViT-B/RTX 3090 相对 B40 的 1.747761 倍（节时 42.783924%）。INP-Former 与 Dinomaly 的九类共有交集单列；缺失的两个作者基线不能补外文献值。P 保留。

图表：[可编辑 SVG 及矢量 PDF](figures/)；[LaTeX 表格片段](tables/)；[背景证据、复算及数字对应表](../../results/task024/README.md)；[中文审查报告](../../reports/TASK-024-PAPER.md)。

## 离线构建

需要 Python 3、已有 pdfLaTeX/BibTeX、Latin Modern 和期刊常用宏包（详见 main.tex）。脚本不下载或安装依赖，不访问 GPU。仓库根执行：

```sh
python -B paper/task024/build.py
python -B tools/task024/verify_paper.py .
```

第一条使用隔离临时目录执行 pdfLaTeX → BibTeX → pdfLaTeX → pdfLaTeX，拒绝未解析的交叉引用、BibTeX 警告及越界盒；可用 `--workdir <仓外目录>` 保留日志。亦可在本目录手动用已有编译工具按同样四步运行（MiKTeX 可加 `--disable-installer`）。不同 TeX 发行版、字体版本或 PDF 元数据可能改变字节，不自动更新正式 SHA 清单。第二条需已有 pypdf。若只阅读或审稿，不需安装任何软件。

复现 013 的 63²→224² 读出时请使用冻结的 \`miispr_math.pixels\`：它保留偶数节点 32² 锚点并双线性读出细分残差，不是对 63² 直接作一次普通插值；这与已停用的相位残差拼接方案是两回事。

## R1 efficiency-focused revision

[Revision notes and evidence boundaries](../../results/task024/revision-q3/README.md). The previous PDF and its independent verification remain anchored to the immutable parent. The current PDF adds a seventh vector figure built from archived aggregate timing diagnostics; all original figures, tables, references and methods are retained. Regenerate it with python -B tools/task024/generate_cost_detail.py before the offline manuscript build. Actual matched score-map/GT panels are not yet available for release.

## R2: 40 cited works

The current [manuscript](main.pdf) retains all 25 R1 references and cites 15 additional formally published works from 2024–2026. [Publication verification and scope](../../results/task024/revision-r2-refs/README.md); [15 claim-to-source mappings](../../results/task024/revision-r2-refs/new-sources.csv). Numerical results, seven figure assets, five displayed tables and the public release boundary are unchanged. Historical R1 files remain at commit c4aa3368fa756b19ad87ec2d5a7ca87dac1218b1.
