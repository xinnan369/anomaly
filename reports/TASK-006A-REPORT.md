# TASK-006A · 光照条件正常性失效机制归因

**等待独立验收。** 十类已见测试数据完成只读归因。四类有已登记并核实的正常开发物件隔离，六类保留独立开发证据的覆盖缺口。光照条件参考在四类正常留出物件上比去条件参考的残差低。固定 M²AD 标注在同一视角复用十灯掩膜，无法据此识别缺陷真正只在哪几盏灯可见。新增实验资源下载 0 字节、训练 0 次。[冻结协议](../instructions/TASK-006A.md) · [结果索引](../results/illumination_attribution/README.md)

## 冻结协议与本地资产

协议先于分析提交于 `ca0d359520eca54e96fca920ae6615561673811e`，文件 SHA-256 为 `2cb1e5e2f6ae214c24cd5212e91c82f953e15018304166af0e7b9b463628805d`。复用 M²AD 固定发布 `05abc5d03167354a7ef98541236b5c0bd00abadf` 和 seed 42。原版官方数组分别来自已验收 TASK-002 和已提交的 TASK-005。B6 来自 TASK-004 冻结产物，B1–B4 来自 TASK-005。PR #6 当时仍开放，从其已推送提交 `18deedcab43895bfedc6f865bd93ec7309a2231d` 建立独立分支，PR 的审查基线为 TASK-005 分支。[资产、检查点及逐类哈希回执](../results/illumination_attribution/evidence/asset-audit.json)

以类别、物件名、正常／异常身份、视角与光照索引对齐。正式方法共核对 50 组 VICAD 设置和 19 组原版基线，对齐 57,876 条视角记录与 4,823 条物件记录。复算 O/I-AUROC 与已存结果相差小于 (10^{-5}) 个百分点，AUPRO 引用冻结正式指标。对相同官方方法核验输入身份、掩膜、分数、原版融合图及检查点绑定。Dinomaly/Doll 的原版失败留空，独立稳定版未并入本轮原版对照。逐物件、视角和正常开发物件级明细存放在 `E:/date/task-006a`，索引记录各文件 SHA-256。[所有方法指标](../results/illumination_attribution/tables/gaps.csv)

## 十类差距与空间分辨率

下表为 B6 减原版基线的 AUPRO，单位为百分点。逐类 O-AUROC、I-AUROC 和各机制统计随表交付。[完整差距表](../results/illumination_attribution/tables/baseline-gaps.csv) · [逐类机制表](../results/illumination_attribution/tables/category-attribution.csv)

| 类别 | Dinomaly | INP-Former |
| --- | ---: | ---: |
| Car | −20.41 | −13.91 |
| Cube | −1.12 | +0.30 |
| Doll | 原版失败 | −12.14 |
| Ring | −0.42 | −7.12 |
| Bird | −7.70 | −7.36 |
| Motor | −0.60 | +2.19 |
| Teapot | −7.43 | −7.53 |
| Tube | −6.46 | −23.57 |
| Dice | −11.61 | −12.53 |
| Holder | −14.85 | −15.11 |

3,260 个保留正像素的视角中，2,816 个缺陷面积不超过 0.1%，其余 444 个面积不超过 1%。正掩膜覆盖的 16×16 patch 均混入背景像素。将两种官方原始融合图池化至同一 16×16 网格后，小缺陷前景减背景的非正率变化很小。按类别等权计算，Dinomaly 为 1.24% 至 1.28%，INP-Former 为 0.06% 至 0%。这项诊断只测量前景均值是否领先背景，无法给出 AUPRO 的因果分解。小缺陷和粗网格是空间限制，现有结果不足以将差距单独归于分辨率。正常区域响应分别用正常物件背景、异常物件掩膜外响应及同视角正常分数第 95 百分位汇总。异尺度原始值仅作各方法内部比较。[面积和分辨率](../results/illumination_attribution/tables/resolution.csv) · [正常区域响应](../results/illumination_attribution/tables/normal-region.csv)

## 光照标注、均值衰减与失败样例

官方清单的 5,080 个有掩膜路径的视角均为十灯共用一个 PNG。归档的 224×224 官方数组中，3,260 个视角的十灯均有正像素，另 1,820 个视角的十灯均为空。逐个读取后者的本地原尺寸 PNG，**1,820 个原掩膜均非空**。按官方的二值化、双线性缩放和整数导出重放，这些掩膜在 224×224 只剩小于满量程的像素，整数导出后全部变空。正式协议及原结果保持原样。光照可见性和掩膜消失分别记录，不能用共享掩膜断言光照对人眼可见性的影响。[可见性及掩膜证据](../results/illumination_attribution/evidence/visibility-provenance.json)

可以从响应本身检验均值衰减。以缺陷并集内均值减同视角背景均值为单灯响应，B4 在 38 个视角仅 1–3 盏灯为正，其中 29 个十灯均值非正。107 个有 4–9 盏正响应的视角中有 3 个均值非正。十类的 B4 类内中位数再等权平均，均值响应约为最强单灯的 69.6%。例如 Tube 的 `scratch_1_025` 在 240° 的最强单灯差值为 +0.1845，十灯均值为 −0.0320。最强单灯是事后描述上界。另提供实际失败样例和按方法内部百分位差选出的图像案例，其中绘图色标逐图独立，禁止用颜色强度横比方法。[逐灯统计](../results/illumination_attribution/tables/lights.csv) · [正响应灯数](../results/illumination_attribution/tables/light-support.csv) · [失败案例](../results/illumination_attribution/tables/failures.csv) · [定位案例图](../results/illumination_attribution/figures/localization-cases.pdf)

## 正常原型距离与预测残差

以同一视角的融合前景减背景差值计算 Spearman，十类等权平均为 **0.059**，类内范围 −0.052 至 0.195。B2 与 B3 同为正的类别等权比例为 93.17%，仅 B2 为正 5.43%，仅 B3 为正 1.02%，两者共同非正 0.38%。说明预测残差可以提供原型距离未覆盖的个别定位信号，原型距离在这个口径下提供了更多单独命中。两者均为正时仍可能在背景产生高响应，所以这些比例不同于 AUROC 或 AUPRO。局部稳定性加权保留为辅助研究，正式指标仍沿用 TASK-005。[配对统计](../results/illumination_attribution/tables/pairing.csv)

## 正常开发和负对照

Car、Cube、Doll、Ring 每类用 TASK-004 已登记的 24 个 fit 物件计算条件统计，另 6 个正常 validation 物件用于只读诊断。fit、validation、官方 test 三集合物件身份两两零交叉。缓存顺序、层和实际文件哈希已核实。其他六类未使用缺少同等独立 fit 参考的产物补作正常开发验证。细粒度分布按 1,440 个类别、视角、光照、层单元汇总，每单元方差基于 6 个留出物件。[隔离证据](../results/illumination_attribution/evidence/normal-splits.json) · [逐单元分布](../results/illumination_attribution/tables/development.csv)

| 特征层 | 正确条件参考 | 循环错配一灯 | 同视角取消光照条件 | 非学习型九灯参考 | 正确条件参考的样本方差中位数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4 | 0.0850 | 0.1330 | 0.1263 | 0.0677 | 0.000265 |
| 8 | 0.1311 | 0.1902 | 0.1754 | 0.0990 | 0.000483 |
| 12 | 0.2279 | 0.3535 | 0.3118 | 0.2094 | 0.001351 |

正确条件参考的残差在四类均低于取消光照条件和错配对照；四类平均残差降低分别约为 0.057 和 0.078。每层的条件方差分位数不同，12 层的第 10 至 90 百分位为 0.000302 至 0.007890。均匀乘二复核了 69 组物件与视角排序不变。这些是正常开发或数学负对照结果，无法单独证明异常信号更易分离。[开发分层汇总](../results/illumination_attribution/tables/development-layers.csv)

## TASK-006B 可行性与停止条件

最多 24 个相互独立的 fit 物件意味着每个条件单元的样本协方差秩至多 23。空间位置和照明观测不能当作额外独立物件。仅保存每类别、视角、光照、层的标量位置和尺度需 2,880 字节，扩展到 patch 需 737,280 字节，每 patch 每通道存两项需 566,231,040 字节（540 MiB），还不含已有原型及缓存。增量标量评分为每个单元一次查表、平移和缩放，不需要额外骨干前向。这是参数与存储估算，未测新模型时延。[可行性成本](../results/illumination_attribution/evidence/feasibility.json)

**建议暂缓授权 TASK-006B。** 若取得独立确认数据，先在互斥的正常 fit／validation 物件上登记共享或收缩的低维条件估计，冻结比较口径，并保留正确条件、错配、无条件和均匀缩放对照。若发现身份交叉、缺少独立确认数据、正确条件在物件级留出无法复现收益、收益可由均匀缩放解释，或资源成本超出事先批准的预算，则停止正式验证。十类现有结果均为探索性。当前证据支持条件正常性值得研究，尚无法确认论文创新或宣称 SOTA。

## 执行与自检

本机采用 Windows Python 3.13.2、NumPy 2.3.5、SciPy 1.17.1 和 Matplotlib 3.10.9。读取只读数组与原掩膜，不调用 GPU、不下载数据／依赖、不运行训练。随机分析不适用，输入固定为已有 seed 42。十类归因各约 5–32 秒，四类正常开发各约 25–28 秒。既存 82 项与本轮新增 6 项测试在锁定 WSL2 环境通过。离线保护在 DNS 前阻断网络请求，并通过合成测试。GitHub PR 元数据与授权发布独立于实验资源预算。[测试日志](../results/illumination_attribution/evidence/unittests.log) · [小型公开证据哈希](../results/illumination_attribution/evidence/published-hashes.json)

以下命令使用只读输入。明细汇总首版为 summary-v1，summary-v2 纠正了空评估掩膜字段的命名，两版评分和隔离证据一致。复跑时为各阶段指定新的外部输出目录，并让下游命令指向相应目录。

```powershell
python -B -u -m tools.attribution.analyze --manifest D:/vicad-syn/task-002-stage2/dataset/jsons/meta_unsupervised.json --ablation E:/date/task-005/ablation --frozen D:/vicad-syn/task-004/run-v2 --official E:/date/task-005/official-attempts/restart-20261125-071848 --task002 D:/vicad-syn/task-002-stage2 --output E:/date/task-006a/attribution-v1
python -B -u -m tools.attribution.development --manifest D:/vicad-syn/task-002-stage2/dataset/jsons/meta_unsupervised.json --frozen D:/vicad-syn/task-004/run-v2 --output E:/date/task-006a/development-v1
python -B -u -m tools.attribution.summarize --attribution E:/date/task-006a/attribution-v1 --development E:/date/task-006a/development-v1 --task002 D:/vicad-syn/task-002-stage2 --official E:/date/task-005/official-attempts/restart-20261125-071848 --output E:/date/task-006a/summary-v2
python -B -u -m tools.attribution.light_support --manifest D:/vicad-syn/task-002-stage2/dataset/jsons/meta_unsupervised.json --ablation E:/date/task-005/ablation --official E:/date/task-005/official-attempts/restart-20261125-071848 --task002 D:/vicad-syn/task-002-stage2 --summary E:/date/task-006a/summary-v1 --bird-dataset E:/date/task-004-bird --holdout-dataset E:/date/task-004-holdout --output E:/date/task-006a/light-support-v3
python -B -m tools.attribution.cases --summary E:/date/task-006a/summary-v1 --manifest D:/vicad-syn/task-002-stage2/dataset/jsons/meta_unsupervised.json --ablation E:/date/task-005/ablation --frozen D:/vicad-syn/task-004/run-v2 --task002 D:/vicad-syn/task-002-stage2 --output E:/date/task-006a/summary-v2/localization-cases-v3.pdf
python -B -m tools.attribution.package_findings --summary E:/date/task-006a/summary-v2 --light E:/date/task-006a/light-support-v3 --output E:/date/task-006a/findings-v2
```
