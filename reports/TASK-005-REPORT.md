# TASK-005 · 完整基线对照与 seed 42 消融

十二组新增官方基线均已完成训练和冻结评价。最后一组 Holder/INP-Former 于北京时间 2026-11-28 23:40:59 完成。十类 seed 42 正式消融及物件级区间齐备。受控时延测试待独占 GPU 条件，原 PR 保持草稿，整体验收待定。[结果索引](../results/comprehensive_evaluation/README.md) · [任务协议](../instructions/TASK-005.md) · [PR #6](https://github.com/xinnan369/anomaly/pull/6)

## 训练与中断记录

固定上游 `a606aa0e1614f23dad70da26430dd66095192141`、M²AD 发布 `05abc5d03167354a7ef98541236b5c0bd00abadf`、本地 DINOv2 权重、官方损失和优化器、batch 12、seed 42。十二组均完成连续 100 轮。Dice 两模型各 29,000 次更新，其余十组各 30,000 次。Holder 使用发布清单中的 69 个测试物件、828 个视角和 8,280 张图像。原来的 TASK-002 Dinomaly/Doll 失败、独立稳定版和历史恢复版身份继续保留。[资源和清单审计](../results/comprehensive_evaluation/evidence/resource-audit.json) · [队列回执](../results/comprehensive_evaluation/tables/official-progress.csv)

首次 Bird/Dinomaly 作业在北京时间 11 月 25 日 00:27 前后随 WSL 实例中断。最后日志为 20,400 步，已保存回执为 67 轮、20,100 步，最后一个检查点写入不完整。上游保存格式也缺少严格续训所需的完整随机状态。本次 12 组来自独立目录 `E:/date/task-005/official-attempts/restart-20261125-071848`，Bird 从固定种子重新初始化。原中断文件及哈希保留。首次多种子队列另有列表索引错误，修复后完成了已登记的 72 条扩展记录；按负责人随后给出的指示，本次新增分析仅使用 seed 42，扩展产物原样保存在本地。[中断证据](../results/comprehensive_evaluation/evidence/interruption.json) · [扩展产物索引](../results/comprehensive_evaluation/evidence/deferred-repeat-index.json)

## 十二组冻结评价

三项指标依次为 O-AUROC、I-AUROC、AUPRO，单位为百分比。训练到最终检查点后才运行正式 Synergy 评价。检查点、配置和原始及融合预测的哈希绑定见证据索引。

| 类别 | Dinomaly | INP-Former |
| --- | --- | --- |
| Bird | 77.70／75.51／91.08 | 81.60／73.30／90.74 |
| Motor | 98.90／92.66／95.23 | 89.20／67.59／92.44 |
| Teapot | 100.00／94.88／97.60 | 93.20／86.96／97.70 |
| Tube | 98.30／84.65／72.45 | 81.40／72.20／89.56 |
| Dice | 96.40／94.58／90.85 | 92.80／87.77／91.77 |
| Holder | 100.00／87.73／97.78 | 100.00／87.18／98.04 |
| 六类等权宏平均 | 95.22／88.33／90.83 | 89.70／79.17／93.38 |

加上 TASK-002 已验收的同环境成绩，对 INP-Former 的共同覆盖为十类。原版 Dinomaly 的共同覆盖为九类，Doll 的严格原版失败继续留空。B6 在十类的 **82.43／69.25／82.20%** 低于 INP-Former 的 **85.13／77.09／91.88%**。九个共同类别上，B6 为 **85.94／70.73／83.10%**，Dinomaly 为 **94.17／86.92／90.95%**。作者公开结果单列。现有同环境结果支持继续研究定位机制，尚不支持全面优于原版官方基线的论文主张。[本机主表](../results/comprehensive_evaluation/tables/local-results.csv) · [共同覆盖比较](../results/comprehensive_evaluation/tables/same-coverage-baseline.csv) · [作者公开参考](../results/vicad_refinement/metrics/published-baseline-reference.csv)

## seed 42 消融与统计

十类、十个设置、100 条正式结果。B0、B6 使用 TASK-004 冻结产物，其余设置复用原检查点及特征缓存。对 8,388 个融合视角，按类别、物件名、正常／异常身份及视角逐一核验像素，10 个设置的融合掩膜与冻结记录一致。独立 B2 路径无需实例化预测器；CPU 对 Bird 的固定三个视角抽核 7,680 个值，和存盘的 GPU 结果最大绝对差为 `2.38e-7`。[消融表](../results/comprehensive_evaluation/tables/ablation.csv) · [掩膜核验](../results/comprehensive_evaluation/evidence/mask-audit.json) · [预测器独立性测试](../results/comprehensive_evaluation/evidence/bird-b2-predictor-free.json)

- **多层正常原型。** B2 相比 B1 的 AUPRO 宏平均增加 9.43 个百分点，10/10 类提高。O-AUROC 的宏平均下降 2.44 个百分点。
- **预测残差。** B4 相比 B2 的 AUPRO 宏平均增加 2.83 个百分点，9/10 类提高，I-AUROC 增加 1.71 个百分点。仅使用预测残差的 B3 三项宏平均均低于 B2。
- **局部融合。** B6 相比等权联合评分 B4 的 AUPRO 增加 0.09 个百分点，O-AUROC 增加 0.74 个百分点，I-AUROC 下降 1.01 个百分点。B7 相比 B4 的 AUPRO 在 10/10 类下降。论文主线更适合强调多层正常原型和预测残差的互补性，局部融合以消融和逐类案例呈现。

四项登记对照 × 两个指标 × 十类，共 **80 条**新置信区间。每条均来自固定抽样种子 42005 的 2,000 次物件级配对 bootstrap，保持正常与异常物件分层并同时抽取每个实例的全部视角。O/I-AUROC 重算与官方点估计一致，保留 95% 百分位区间和 Bonferroni 同时区间。AUPRO 保留官方点估计，重采样区间暂无可靠核验。44 条历史 B6/B0 区间原样保留。本轮十类均为已见测试数据，结论属于补充和探索性证据。[宏平均消融](../results/comprehensive_evaluation/tables/macro-seed42.csv) · [组件置信区间](../results/comprehensive_evaluation/tables/component-ci.csv) · [区间图](../results/comprehensive_evaluation/figures/component-paired-bootstrap.pdf) · [正负定位案例](../results/comprehensive_evaluation/figures/bird-localization-cases.pdf)

## 计算成本与剩余范围

RTX 3090 24 GiB、WSL2 Ubuntu 22.04、锁定 Python 3.11.11、PyTorch CUDA 和 ADEval。十二组实际训练约 6.59–7.46 小时，每组冻结评价全程约 10.1–15.3 分钟。训练和评价显存峰值、原始图像推理耗时、参数量和权重大小均列入逐组表。单物件与单视角折算值来自整组吞吐。Bird 的 B2／B6 缓存与原图探针包含 10 和 120 张图像；三层正常原型占 270 MiB。探针在共享负载下采集。整理时本机有其他 GPU 使用，尚未采集可直接作速度排名的同口径独占测量。[十二组成本](../results/comprehensive_evaluation/tables/official-costs.csv) · [缓存探针](../results/comprehensive_evaluation/evidence/bird-runtime.json)

## 证据与复现

新增实验资源下载为 **0 字节**。所有数据、模型权重和完整数组留在仓库外。固定协议、TASK-001 至 TASK-004 既有结果均保留。已运行既有 74 项及新增 5 项单元测试，下载回归仅使用模拟。仓库只存状态、指标、图表及哈希等小型证据。以下只读入口重新核验所选的独立运行，使用 Windows 原生 Python 3.11 或同一锁定 WSL 环境。

```powershell
$work = 'E:/date/task-005'
$attempt = "$work/official-attempts/restart-20261125-071848"
$maskAudit = "$work/evidence/restart-20261125-071848/mask-audit.json"
python -B -m tools.comprehensive.verify_official --root $attempt --upstream 'D:/vicad-syn/task-002-stage2/inputs/upstream' --output "$work/official-verification-next.json"
python -B -m tools.comprehensive.collect --work $work --official-root $attempt --mask-audit $maskAudit --output "$work/export-next"
```

十二组检查点实际字节的 SHA-256 已由汇总脚本重新核对并绑定 Synergy 回执。独立逐字节复核仍在执行。[自检和复核进度](../results/comprehensive_evaluation/evidence/verification.md)
