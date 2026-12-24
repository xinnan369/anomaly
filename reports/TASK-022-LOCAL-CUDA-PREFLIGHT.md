# TASK-022｜冻结程序在本机 CUDA 上的合成联调

**结论：冻结的编码、匹配、读出和区域评分在 RTX 3090 上可以运行。Eyecandies 的真实定位结果仍未测。** 本轮没有读取任何真实样本，没有正常拟合、校准或公开测试；公开队列仍为 **0/500**。合成联调不消耗唯一一次评价，也不能证明 C12 优于 B12 或非劣于 B24。

[Issue #70](https://github.com/xinnan369/anomaly/issues/70) · [原草稿 PR #72](https://github.com/xinnan369/anomaly/pull/72) · [冻结手册](../results/eyecandies_transfer/PROTOCOL.md) · [先前十包核验](TASK-022-CPU-PREPARATION.md) · [实测 JSON](../results/eyecandies_transfer/runtime-preflight/synthetic-cuda.json) · [可复跑脚本](../results/eyecandies_transfer/runtime-preflight/synthetic_cuda.py)

## 实际运行及边界

2026-12-24 23:32（UTC+8），在 WSL Linux、本机 NVIDIA GeForce RTX 3090、PyTorch 2.2.2/CUDA 12.1、torchvision 0.17.2、ADEval 1.1.0 环境，核对工作树 `5ca93dfc4626964d21a380ef2f81bdd2f2f0ef94`、冻结实现 `7bb7b45beeed80689a6a74751a0d9d2b4564d903` 与上游 `a606aa0e1614f23dad70da26430dd66095192141`。读取已在本机保存、经 SHA-256 匹配的 ViT-B/14 reg4 权重；没有下载依赖、权重或数据集。

- 临时生成六张不同的 320×256 RGB PNG，实际经白名单路径、逐文件摘要、PIL 双线性缩放和冻结的六灯入口。经第 8 个 block、去 CLS/四个 register 与归一化后，O/H/V/D 的有效空间分别是 32×32、32×31、31×32、31×31，每个灯位为 768 维。临时图未用于论文，已自动删除。
- 四相位各六次合成参考编码、六次合成查询编码，共 48；参考库仅重复一个人造参考到固定 18 槽以覆盖匹配张量形状。**不是 18 个独立正常参考，没有测留一拟合、gamma、阈值或真实查询时间。** 通过同灯同相位 5×5 匹配、双行查询一致性、6 主方法及 8/20 方向读出，共 34 张有限的 224×224 图；P12 与 A6 的逐件分数排序后完全相同。
- 对复制的合成分数及人造小掩膜实际调用原 ADEval/50-bin 管线和两个 AUPRO 截断，后端返回 OK。没有读取官方掩膜、异常标签、文件身份或辅助通道。没有把人造指标抄入研究结果表。
- CUDA 启动前连续三个设备样本空闲 22,242–22,246 MiB、利用率 14–16%；进程限制为卡容量的 12.5%。本进程 PyTorch 分配/保留峰值 **1,384.64 / 2,116 MiB**，进程峰值 RSS **1,268.77 MiB**。共卡、单个生成件、重复参考槽的运行数字**不是**正式 18 件正常资源探针、独占时延、全流程显存上界或完工时间；不据此跨任务宣称加速。

原入口 `python -B -m unittest discover -s tests/task022 -v` 通过 36/36；`python -B -m tools.task022.audit --public` 在上述既有 head 核对 36 项归档摘要，600 个合成加权 AP 与独立直算最大差 2.23×10⁻¹⁶ 以下，Q 的最大残差 2.78×10⁻¹⁷ 以下。覆盖拒绝不完整封存、私测/辅助成员、错灯和重复身份。在真实数据上仍须独立重验正式入口，不用本次合成通过代替身份核查。

## 真实队列为什么没有打开

- [作者项目页](https://eyecan-ai.github.io/eyecandies/)明确将正常样本面向训练、验证，并要求研究使用者引用原论文；[作者下载文档](https://eyecan-ai.github.io/eyecandies/download)发布十个归档入口。这支持研究用途的解释，不等于已有数据独立许可证、镜像再发布授权、不可变文件修订号或逐包作者散列表。仓库 GPL 的对象是代码，不将其延伸至独立 TAR。
- 十包已在本机，运输字节与已知对照 10/10 匹配，不需要重下。8 包的固定第三方镜像 LFS 摘要及另 2 包作者来源副本的重复校验，意义见[此前核验](TASK-022-CPU-PREPARATION.md)。本轮未能从发布方取得可独立匹配十包的不可变版本/摘要或更明确的数据条款。未倒填获取计划或数字签名；合法既有缓存不需要重新发起下载，也不因落盘而自动补齐来源与权利证据。
- 按[冻结清单约定](../results/eyecandies_transfer/manifest-rules.json)，来源、版本、权利、独立完整性记录及选择性提取记录齐全后，才进入纯正常阶段；团队既往公开标签暴露情况尚未知。如获权利方确认，先离线比对现有缓存、限制为正常 RGB、安全提取及跨组内容去重。正式正常探针用首类 18 件参考及首件校准样本，先提交正常冻结回执；随后才可盲预测，十类封存后评分。现阶段仍无真实 AP、AUPRO、误报或时效结论。

## 同环境复核

在干净的任务分支运行；环境变量为既有仓外离线源码和冻结权重路径。脚本没有数据集参数。不满足显存、空闲窗口和内存门槛则退出，不占用正式计时设备。该脚本及本报告未改动冻结预测/评分实现。

```bash
python -B -m unittest discover -s tests/task022 -v
python -B -m tools.task022.audit --public
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python -B \
  results/eyecandies_transfer/runtime-preflight/synthetic_cuda.py \
  --repo "$PWD" --upstream "$UPSTREAM" --weights "$WEIGHTS"
```
