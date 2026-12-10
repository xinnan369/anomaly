# TASK-008C · NRC-AD 正常机制前置报告

**决策为 BLOCKED_ALIGNMENT。** 十类正常 RGB 的几何门槛已完整审核，0/10 类、0/60 物件视角组达到预登记要求。H1/H2、正常缓存拟合和开发评分均未开始。此停止结论反映固定诊断未取得足够的可匹配覆盖，无法由此判断范围外的配准精度或 NRC-AD 的统计机制是否成立。独立确认仍为 BLOCKED_INDEPENDENT_CONFIRMATION。[授权](https://github.com/xinnan369/anomaly/issues/23) · [冻结协议](../instructions/TASK-008C.md) · [证据索引](../results/nrc_mechanism/README.md)

## 前置身份、实现与冻结顺序

精确父提交为 1ed954ad2448006af1e4de381bde9507a8c04512。008B 研究审查为 ACCEPTED_WITH_CLARIFICATIONS，原 VICR 方案决定为 REVISE。只读核对现有发布清单及 P0 账本，180 fit、60 校准、59 开发物件与冻结角色一致。几何阶段每类只读 fit 清单前三件的 000/180 两视角，每视角十灯。原始 RGB 通过公开发布身份绑定，600 张输入逐图 SHA-256 留仓库外。训练缓存完整 SHA、数值和 fit 近重复核验属于几何通过之后的阶段，本轮停止于它们之前。[008B 验收](https://github.com/xinnan369/anomaly/pull/22#pullrequestreview-6273649857) · [外部哈希](../results/nrc_mechanism/external-hashes.json)

虚拟测试在正常 RGB 读入前完成。用已知平移和亮度变化校验位移尺度、边界及低纹理计数，验证目标隔离、共同重命名不变、仅目标身份错配改变重叠而保留边际，以及条件分区差恒等式。第一次均匀上下文回归在最小温度处出现最大约 8.74e-11 的非零冲突，源于对大幅常数的减法舍入。显式居中对数权重后，原容差与原测试全部通过。失败日志留在外部。真实数据前冻结提交为 6d57685f6973a68f5415d9d390d02bd50c570086。[虚拟单测](../results/nrc_mechanism/virtual-tests.log)

## 540 对局部配准诊断

固定使用 224 尺度上的 256 个候选中心，梯度幅值相似度配合峰值唯一性及双向一致性。预登记要求每对的有效覆盖至少 50%，且至少 90% 的有效点位移不超过 3.5 像素。组内九对均达标后计组通过，每类至少 5/6 组，总体至少 9/10 类。全程未修改阈值、分母或样本。

共 138,240 个候选锚点，16,587 个有效（12.00%）。有效点中 16,168 个（97.47%）位移不超过 3.5 像素；461/540 对达到该位移比例条件。最高单对覆盖只有 38.67%，所有 540 对均未达 50% 覆盖门槛。选中锚点上的小位移不能外推到未匹配区域。

| 类别 | 有效覆盖率（合并候选点） | 有效点中位移 ≤3.5 px | 组通过 |
| --- | ---: | ---: | ---: |
| Bird | 9.61% | 98.04% | 0/6 |
| Car | 11.02% | 95.93% | 0/6 |
| Cube | 9.38% | 99.23% | 0/6 |
| Dice | 30.31% | 98.97% | 0/6 |
| Doll | 17.16% | 97.81% | 0/6 |
| Holder | 7.13% | 92.29% | 0/6 |
| Motor | 7.88% | 98.90% | 0/6 |
| Ring | 5.75% | 96.48% | 0/6 |
| Teapot | 7.59% | 93.52% | 0/6 |
| Tube | 14.16% | 97.85% | 0/6 |

失效按首个失败环节计数。边界 46,980、低纹理 54,180、低相似 3,801、搜索触边 2,118、峰值歧义 11,574、反向失败 2,616、双向不一致 384。模板及搜索窗口在固定网格边缘排除了每对 87 个锚点，仍计入 256 分母。主要缺口是候选范围内可匹配性不足。不能将弱纹理、光照差或匹配失败直接解释为真实几何偏移。名义灯位只用于条件索引，跨视角映射、物理灯方向和缺陷物理可见性均未验证。[逐对数据](../results/nrc_mechanism/pairs.csv) · [各类各灯的失败](../results/nrc_mechanism/by-light.csv) · [物件视角组](../results/nrc_mechanism/groups.csv)

## 停止阶段与复算

读入正常 RGB 和配准在 Windows CPU 上用时 37.12 秒，使用 OpenCV 4.13.0、NumPy 2.3.5、Pillow 12.2.0，四个读图线程。虚拟张量 seed 为 42011。预登记的十个错配置换、拟合温度/MAD、正常阈值和 10,000 次 bootstrap 未生成；H1/H2 无实测值或区间。新增实验资源下载、训练、模型前向、提取特征、打开缓存张量体、读取官方测试图像/特征/掩膜、合成缺陷及新异常评分均为 0。几何命令退出 0 表示审计运行完整，科研结果由回执 BLOCKED_ALIGNMENT 决定。[阶段状态](../results/nrc_mechanism/phase-status.json) · [执行回执](../results/nrc_mechanism/alignment-receipt.json)

~~~powershell
python -B -m unittest discover -s tests/attribution -p test_nrc_e0.py
python -B -u -m tools.attribution.nrc_alignment --manifest D:/vicad-syn/task-002-stage2/dataset/jsons/meta_unsupervised.json --initial D:/vicad-syn/task-002-stage2/dataset --bird E:/date/task-004-bird --holdout E:/date/task-004-holdout --output E:/date/task-008c-nrc/alignment
~~~

相同冻结版复算需选择新的外部输出目录。正式交付保留历史结果，在独立堆叠 PR 待验收。TASK-008D/E 未启动。

## 交付自检

5 项虚拟单元测试、Ruff 和 Git 差异检查通过。核对了 22 个变更路径、189 处 Markdown 相对链接目标、9 个暂存证据哈希和 10 个外部证据哈希。600 条图像账目身份唯一，540 对光照的锚点分类计数均可复算。与父提交比对后，历史文件仅有六份项目状态文档更新，预登记提交中的文件保持原样。
