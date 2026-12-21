# TASK-019 · 多光照互补相位采样

[Issue #62](https://github.com/xinnan369/anomaly/issues/62) · [冻结协议](../instructions/TASK-019.md) · [结果索引](../results/complementary_phases/README.md) · [预查回执](../results/complementary_phases/preflight.json)

## 2026-12-21 · E3 单次离线评价完成，待独立验收

**GO_PHASE_EFFICIENCY_EXPLORATORY。** [冻结指令](../instructions/TASK-019-E3.md)下 17 项判据全过。无首错，无未评分类别。十类均属已见样本，只作探索。两个研究问题分别得到以下结果。

1. **同预算定位。** 20 张 C20 相对 20 张 B 的宏 Pixel AP 提高 0.32948 个百分点，校正区间 [0.18552, 0.52687]。8 类提高，Cube、Holder 下降。去掉 Teapot 后增益最小，仍为 +0.22837，高于完整增益的一半。
2. **逼近 40 张平均。** C20 对 B40 的像素 MSE 为 B 的 15.17%。相对 B40 的 AP 差约 +0.00039 个百分点，达到预设非劣门槛，不能据此主张等效或优于 B40。保留 B40 相对 B 增益的比例 1.00120，普通 95% 区间 [0.88345, 1.11370]。这里只衡量等价查询量，未测实际编码加速。

**继续保留 P。** C20 相对 P 提高 0.16166 个百分点，仅 5 类正向，校正区间跨零。晋级条件中的点差、下界和正向类别数均未达到。P 的历史增益 +2.19178 点为 014 的 P−A，#61 核心补充已验收，不计入本次贡献。

### 逐类 Pixel AP 与机制检验

单位为 %，差值为百分点。[全部原始点估计](../results/complementary_phases/e3-v1/points.csv)以比例存储。固定点 B 使用 Bcal，排名共享 B 图。

| 类别 | B | P | B40 | C20 | C20−B |
|---|---:|---:|---:|---:|---:|
| Bird | 8.49098 | 8.40791 | 8.70223 | 8.75036 | 0.25938 |
| Car | 13.65111 | 13.59123 | 13.90917 | 13.92338 | 0.27227 |
| Cube | 14.51595 | 14.92970 | 14.47298 | 14.48917 | -0.02678 |
| Dice | 27.22054 | 27.60811 | 27.56175 | 27.56837 | 0.34782 |
| Doll | 20.93561 | 21.02531 | 21.11665 | 21.05849 | 0.12288 |
| Holder | 5.45849 | 6.39728 | 5.50255 | 5.43781 | -0.02068 |
| Motor | 26.68130 | 26.37651 | 27.58834 | 27.58184 | 0.90054 |
| Ring | 2.92546 | 3.16367 | 3.10563 | 3.09444 | 0.16899 |
| Teapot | 31.75898 | 31.48452 | 32.93119 | 32.99846 | 1.23947 |
| Tube | 4.34022 | 4.67261 | 4.37901 | 4.37114 | 0.03092 |
| 宏平均 | 15.59786 | 15.76569 | 15.92695 | 15.92735 | 0.32948 |

| 共同主检验 | 点估计 | 普通 95% | 双侧校正区间 |
|---|---:|---:|---:|
| C20−B | 0.329481 | [0.220020, 0.481031] | [0.185515, 0.526871] |
| C20−B40 | 0.000394 | [-0.036336, 0.038801] | [-0.047888, 0.056023] |
| C20−P | 0.161660 | [-0.010046, 0.481548] | [-0.086084, 0.584042] |
| E_C/E_R | 0.757784 | [0.756477, 0.759097] | [0.755997, 0.759558] |
| E_C/[(E_H+E_V)/2] | 0.611624 | [0.609816, 0.613405] | [0.609140, 0.614021] |
| M_C/M_B | 0.151678 | [0.149950, 0.153406] | [0.149354, 0.153923] |

十类等权，整件携带全部视角和方法，按类内正常与异常分层。seed 420123，10,000 次配对重抽，历史权重逐项相等。机制先按节点、视角、件、类聚合后取比。校正分位为 1/240 和 239/240。按未舍入值判定。[区间及判决](../results/complementary_phases/e3-v1/summary.json)包含留九类、相对 P 晋级和首失败判定。

### 消融与门控

下表各数值为宏百分比。全量 AP 为主分析。条件 AP 限通过门控的物件，拒绝式 AP 将未通过门控的正像素保留在召回分母。B 行的固定点召回与 tiny 用 Bcal。

| 方法 | 全量 AP | 条件 AP | 拒绝式 AP | .30 | .05 | 召回 | tiny |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 13.57390 | 15.20638 | 14.11067 | 97.48715 | 90.43721 | 86.76435 | 80.80616 |
| B | 15.59786 | 17.40305 | 16.19879 | 97.76079 | 91.29658 | 87.72356 | 82.05440 |
| P | 15.76569 | 17.54495 | 16.33133 | 97.80765 | 91.42969 | 87.81900 | 82.00951 |
| B40 | 15.92695 | 17.76548 | 16.54505 | 97.80605 | 91.40130 | 88.03332 | 82.40086 |
| C20 | 15.92735 | 17.76125 | 16.54262 | 97.79726 | 91.41249 | 88.02691 | 82.40808 |
| R20 | 15.91834 | 17.75868 | 16.53704 | 97.79119 | 91.38855 | 87.99545 | 82.33326 |
| D20 | 15.73380 | 17.54609 | 16.34060 | 97.77327 | 91.29007 | 87.85723 | 82.09888 |
| H20 | 15.90816 | 17.75183 | 16.52948 | 97.78857 | 91.38715 | 88.05852 | 82.30489 |
| V20 | 15.86833 | 17.70130 | 16.48348 | 97.80117 | 91.37666 | 87.98676 | 82.39621 |
| Cflip | 15.89480 | 17.73559 | 16.51517 | 97.79162 | 91.39322 | 88.00078 | 82.32140 |

| AP 对照（百分点） | 点差 | 普通 95% |
|---|---:|---:|
| C20−R20 | +0.00901 | [-0.04250, +0.05771] |
| C20−D20 | +0.19355 | [+0.08357, +0.32451] |
| C20−H20 | +0.01919 | [-0.02461, +0.07895] |
| C20−V20 | +0.05902 | [-0.00210, +0.13915] |
| C20−Cflip | +0.03254 | [-0.03643, +0.11171] |
| Cflip-B | +0.29694 | [+0.19607, +0.43456] |

C20 在设计期望和本次落地中都更接近完整平均。AP 对 D20 的差值区间为正，但对 R20、H20、V20 及反向 Cflip 的区间均跨零。Cflip 相对 B 也有正增益。证据支持互补采样的预算价值，尚不能把 AP 收益独立归因于最优灯配对或单一方向。未使用反向结果选方案。

### 实用代价与风险

[固定阈值计数](../results/complementary_phases/e3-v1/fixed.csv)使用严格大于。各类阈值不同，合计像素数与宏平均率的分母不同。

| 方法 | 报警面积 | TP | FP | 正常域 | 正常报警件 |
|---|---:|---:|---:|---:|---:|
| B 原阈值 | 6711773 | 69334 | 6642439 | — | — |
| Bcal | 5918132 | 69005 | 5849127 | 4291 | 179 |
| P | 5581054 | 69136 | 5511918 | 4433 | 181 |
| C20 | 5988341 | 69200 | 5919141 | 3674 | 178 |

B 原阈值仅补报面积、TP/FP 和命中诊断，正式固定点按 Bcal。C20 比 Bcal 多报 70209 像素，其中 TP +195、FP +70014。比 P 多报 407287 像素，其中 TP +64、FP +407223。正常件域数减少 759，低于 1.10 倍护栏，但正常报警面积由 350431 增至 355165。碎片减少不代表误报面积减少。

| C20−P（百分点） | 点差 | 普通 95% |
|---|---:|---:|
| normal_objects | -1.500000 | [-3.500000, +0.000000] |
| normal_pixels | +0.003931 | [-0.001661, +0.010095] |
| pro05 | -0.017202 | [-0.092854, +0.067221] |
| pro30 | -0.010385 | [-0.040782, +0.018161] |
| recall | +0.207908 | [+0.007669, +0.418117] |
| tiny | +0.398575 | [+0.197895, +0.620883] |

正常像素和报警件率差上界分别低于 +0.10 和 +5.00，其余四项下界均高于 −1。各类首次达到 50% 召回时，7px 邻近背景 FPR 宏差为 −0.10167 个百分点。每类 near 表另报 50%、75%、90% 召回与 7、14px 的 6 组独立读数。

R0 误报 20/200、漏检 94/499。94 件共有 10481 个正像素，未筛样时 C20 命中 4380 个，P 命中 4317 个。按 016 原相位与 fit P99 higher 统计，[0–3 灯组](../results/complementary_phases/e3-v1/groups.csv)共 10834 个正像素，C20、Bcal、P、B40 各命中 1245、1132、1092、1251。高响应灯数不代表物理可见灯数。相对 B40 的[分层误差](../results/complementary_phases/e3-v1/mse.csv)中，B 到 C20 的宏 MSE 在正像素由 2.0894e−4 降至 1.6360e−5，背景由 9.7383e−6 降至 1.4791e−6，高分尾部由 1.9062e−4 降至 1.2761e−5，7px 边界由 5.4373e−6 降至 1.0217e−6。尾部按每视角 B40 像素 P99 higher 定义，仅用于诊断。


### 运行、封印与复核

- [授权](https://github.com/xinnan369/anomaly/issues/62#issuecomment-7888684517)仅供已见 E3 一次。原分支 research/task-019-complementary-phases，15b77e3 → 云端准备 a775d25 → [冻结 4866242](../results/complementary_phases/e3-v1/freeze.json) → [预检 7734a41](../results/complementary_phases/e3-v1/preflight.json) → [唯一登记 5a0ae82](../results/complementary_phases/e3-v1/reservation.json)。父线、旧封印、全局权限不变。正常阶段已验收，fit 92.80 秒含 bridge 16.13 秒，净计约 76.67 秒。
- [ENV 有限例外](https://github.com/xinnan369/anomaly/pull/65#pullrequestreview-6430756118)按 fd34f5a 稀疏只读引用，profile.git 指工具检出，producer 指本次算法。Codex 本机 WSL2、RTX 3090、Python 3.11.11、NumPy 1.26.4、SciPy 1.13.0。交接 CPU 首检因 Windows CRLF 的 AGENTS 摘要不符，核实后按 Git LF 复核通过，未改历史内容。原设备检查因包元数据 torch 2.2.2 与编译版本字符串不同而返回 1。生产预检分别验证包版本、运行时 2.2.2+cu121、CUDA 12.1 和 ADEval 1.1.0 四份源码摘要。历史指纹不补造，跨环境 SEPARATE。既往驱动未知、现场 CPU 型号复核边界与 CPU FP32 超差保留。未开启全局确定性算法，使用冻结的分层随机流。
- 执行交接所列命令。新增测试最初使用 8×8 夹具，与 224² 边界掩码不兼容，按正式尺寸修正后 10/10 通过。生产预检 31+10 项通过。历史 Python 环境、LF 检出、单线程 BLAS 与 OMP，PYTHONPATH 包含仓库根及 tests/attribution。依次执行 `python -B -m tools.attribution.e3_once freeze`、`preflight`、`once`，中间依次提交。已消耗授权，不得重跑。CLI 退出 0。无新增实验下载、安装、网络探测、RGB、前向、训练或重编码。
- [访问清单](../results/complementary_phases/e3-v1/access.json)共 150 个仓外输入。先用 013 test4 的 120 份逐灯及 10 份 native 归档，解码 335520 张等价分数图，C20 每灯两张、每相位五张，合计仅传入 167760 张。十类共 100 张方法级预测数组全部封存，随后按类验封并读取 10 份目标与 10 份权重。核对身份、12 视角、正常划分隔离和掩膜摘要。699 件、8388 视角、88383 个正像素、5681 个区域，其中 tiny 5645。逐件 P 面积与 TP 全匹配。100 项历史逐类比较最大绝对误差 4.45e−16 以内。Bird/Car 全量及门控条件 AP 直算核对原样和首尾重抽。
- ADEval CUDA FP32 输入、FP64 统计，50 箱 52 项。官方 .30 与稳定 .30 全部相同，原样 0/100、重抽 0/1000000 触发，官方缺值为零。历史 .05 与稳定积分均核对独立计算，容差 1e−10。本轮未遇零高度段故障，原 E0 官方兼容性 BLOCKED_IMPLEMENTATION 保留。
- [退出回执](../results/complementary_phases/e3-v1/receipt.json)记录 15406.60 秒，约 4 小时 16 分 47 秒。逐类预测封存合计 967.25 秒，逐类评分含核验共 14352.05 秒。峰值 RSS 2.82 GiB，CUDA allocated 4.74 MiB，仓外约 16.05 GiB，最低余盘约 233.26 GiB。仅限分数离线回放，未测模型端到端耗时。
- `python -B -m tools.attribution.e3_public` 退出 0。仅用公开小表核对设计、校准、封印、人口、83880 条方法视角明细至 6990 条方法物件记录、风险、召回、tiny、机制区间与裁决。AP 与 AUPRO 的重抽区间采用已归档量，不能仅从计数重建像素排序或直方图。另运行 `python -B -m tools.attribution.summarize019` 导出汇总。仓外只读 `python -B -m tools.attribution.audit019_local` 核对 240 个文件、登记和访问次序。以私有逐次结果及 NumPy 线性分位复核宏指标、AP 差和护栏，最大差 2.91e−14 以内。完整预测、直方图、日志和逐次分数留在本机隔离卷。未披露个人路径或原始数组。
- 自检见 e3-v1/audit.json。538 处 Markdown 相对链接检查、git diff --check、敏感信息和文件体积检查通过。
- 等待[原草稿 PR #63](https://github.com/xinnan369/anomaly/pull/63)独立验收。以下为历史阶段记录。

## 2026-12-21 · E3 CPU 准备交接

[专项授权](../instructions/TASK-019-E3.md) · [自检](../results/complementary_phases/e3-prep/check.json) · [设备检查](../results/complementary_phases/e3-prep/device.json) · [测试明细](../results/complementary_phases/e3-prep/tests.json)

**E3 NOT_RUN，当前执行端创建真实 attempt 0 次。** 预检发现 BLOCKED_RESOURCE 和 BLOCKED_ASSET。当前卷约 18.3 GiB 可用，未达到 30 GiB。无可见 NVIDIA 设备，未安装 PyTorch 或 ADEval，未挂载历史分数卷。没有打开测试身份、分数、标签或权重。无实验下载、安装、训练、前向或重新采集。没有 C20 测试集 AP 或科研裁决。P 保留。

### 范围与证据

Codex 云端 CPU，Linux x86_64，Python 3.12.16、NumPy 2.3.5、SciPy 1.17.0。依据 #63 起点 `15b77e3a0da0b5a30eec709ed30aa4f74a0e1d07`，从 GitHub 固定提交提取所需文件到隔离目录，无完整本地 Git 检出。准备结果单列 SEPARATE，未做 CUDA 环境等价声明。未生成正式 attempt 指纹。#65 有限例外不追加整改。

- 核验 normal-v1 四段封印的生产 SHA、父提交字段、配置、前序摘要、59 项绑定和 38 项输出。复核 120 组切片及校准阈值表结构。用正常小表重建开发权重和统计量，PASS。首次直接比较 Python 元组与 JSON 数组不相等，归一为 JSON 表示后逐值相等，未更改数据或容差。历史 fit 92.80 秒已含 bridge 16.13 秒。
- [准备工具](../tools/attribution/e3_prepare.py)提供独占封存、只读验封、身份顺序、物件优先的机制误差整理、分层权重回归及全量汇总检查。[逐类评分](../tools/attribution/e3_score.py)从已验收 normal019_score 派生。[流式日志](../tools/attribution/e3_ledger.py)按方法逐行保存 v5 原始记录，内存仅保留数值向量。权重 420123，评分传不含原样的 10000 行，汇总含原样的 10001 行。完整日志和直方图只留仓外。
- 18 项 CPU 单测通过。合成记录复核覆盖原组和置换组。10001 行流式测试使用桩，逐类接入测试使用已归档的合成结果替代直方图采集与设备计算。没有本轮 CUDA 实跑。扩展集 31 项中 30 项通过，检查真实 ADEval 除法位置的一项缺包报错，未标通过。无 pytest，使用 unittest。
- 预计 1,000,100 次官方 .30 调用。即使完全忽略其余耗时，12 小时也仅允许平均约 43.2 ms/次。十方法 8388 视角 FP32 全量预测约 15.68 GiB，未含文件头、日志等。优先逐类流式处理，跨类标签资料延后读取。该估算不能证明正式硬件满足预算。

### 在合格设备接手

核对 PR #63 最新交接 SHA 及远端，确认未在其他机器登记过正式 attempt。在 LF 检出、仓库根目录用已配置的运行时执行下列非实验检查，最后一项参数替换为实际输出卷已有目录。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=.:tests/attribution
python -B -m tools.attribution.e3_prepare check
python -B -m unittest -v test_e3_prepare test_phase_revision_stats test_phase_evaluation test_phase_stats test_phase_revision_diagnostics
python -B -m unittest -v test_e3_prepare test_phase_revision_stats test_phase_evaluation test_phase_stats test_phase_revision_diagnostics test_stable_e0
python -B -m tools.attribution.e3_device "$OUTPUT_VOLUME"
```

本端设备检查参数为当前目录，退出 1，CPU 检查退出 0。以上命令均不启动真实评价。接手端仍须按 [#62 授权](https://github.com/xinnan369/anomaly/issues/62#issuecomment-7888684517) 在原分支完成以下生产工作。

1. 在固定历史提交上核对真实 Git 链、前序提交与授权。接入 #65 固定工具生成实际指纹。结合已有归档布局完成专用入口、只读资产适配、唯一 attempt 登记、运行监控与失败回执。保持旧入口关闭。
2. 接线 normal019_compute、冻结切片及历史 016 诊断。先在独立清单中持久保存输入和预测摘要，验封后才允许评分端读对应目标。共用标签包须等全部相关类别封存。接入门控、历史逐类逐件回归、完整统计和去敏小表审计。严禁直接将旧 virtual 路径改为真实启动。
3. 合成验证完整入口及受控 CUDA 逐次评分、监测资源与截止时间，先提交生产冻结和通过证据。条件满足后沿用本次授权执行一次 E3，不需再次请示。失败保全首错，禁止重试。回报原 PR。

## 2026-12-20 · 受控正常回放，已验收

[补充授权及预登记](../instructions/TASK-019-NORMAL.md)限定本轮止于 development。[原草稿 PR #63](https://github.com/xinnan369/anomaly/pull/63) 分支 `research/task-019-complementary-phases`。**P 逐件复现，C20 通过正常护栏。** E3 未授权，NOT_RUN。无首错或提前停止。未读取测试资产、共用私有明细或 RGB，无下载、安装、训练、模型前向或重编码。旧官方 BLOCKED_IMPLEMENTATION 保留。P Pixel AP 15.76569% 仅为历史值，正常数据未计算 AP 或 AUPRO。

### 执行链与资源

| 提交 | 阶段 | 归档访问数 | 首视角估算秒 | 实耗秒 | 峰值 RSS MiB |
|---|---|---:|---:|---:|---:|
| e83b077 → 059c2eb | [冻结](../results/complementary_phases/normal-v1/freeze.json) | 0 | — | — | — |
| 0374d09 | bridge PASS | 0 | — | 16.13 | 733.8 |
| 0d8d1bf | fit PASS | 130 | 114.54 | 92.80 | 496.1 |
| 3ea7538 | calibration PASS | 130 | 51.82 | 48.87 | 860.1 |
| 089373a | development PASS | 140 | 154.96 | 54.19 | 841.3 |

WSL Ubuntu 22.04，Python 3.11.11、NumPy 1.26.4、SciPy 1.13 系列、torch 2.2.2+cu121。生产命令为 `python -B -m tools.attribution.normal019 run STAGE`，依表序各一次，先验封并提交再推进，不得重复执行。每段退出码 0。设备 allocated 峰值 31232 字节，仅合成使用 CUDA。末次仓外监控 60327 字节，最低余盘约 249 GiB。各阶段 seal.json 绑定前序、版本、资源及表摘要，详见[索引](../results/complementary_phases/README.md)。

### 接入与冻结

[26 项回归及入口测试](../results/complementary_phases/normal-v1/bridge/tests.json)通过。ADEval 1.1.0 CUDA 在 evaluate_class 内用 50 箱、52 项及固定类边界。原样与两种非恒等配对权重下，十个槽位的 AP 依序为 0.50244140625、0.0048828125、1，官方 .30 为 2/3、NaN、1，稳定 .30 与历史 .05 均为 2/3、0、1。仅中间的零高度段触发。连同槽位置换共 60 次主调用，20 次触发，逐次对照直接重复物件复算，容差 1e−10。[调用证据](../results/complementary_phases/normal-v1/bridge/calls.json)仅对应合成样本。

fit 按 013 留一来源及登记摘要核实 10 类各 18 件。420190 固定随机流，120 组设计各含 C/H/V 三族，每族枚举 945 匹配并封存前两名、并列、符号及切片。三阶段分别解码 86400、28800、28320 张逐灯分数图，设计及参照每视角 40 张，C20 每灯两张、每相位五张，实际每视角传入 20 张。另核对原生读出。历史 A/B、F40 对 B40 节点和像素的全程最大绝对差分别为 1.193e−7、9.314e−8、3.577e−7 以内。

校准每类 6 件。[014 预算复核](../results/complementary_phases/normal-v1/calibration/budgets.json)恢复 A、B、Bcal 阈值，P 沿用 A。B 原阈值报 134592 像素。Bcal、B40 和六种 20 张方法各按类取第 K+1 大且严格超过才报警，每法合计 103456，每类阈值处恰一像素，短缺均为零。

### 正常开发结果

59 件、708 视角，Dice 5 件，其他各 6 件。P 逐件面积与 014 完全一致。下表为合计，最大域取最大值，新增及解除为相对 P 的像素数。相对 Bcal 的同口径计数及报警启停见[逐类表](../results/complementary_phases/normal-v1/development/summary.json)。

| 方法 | 像素 | 八连通域 | 报警件 | 报警视角 | 最大域 | 边缘像素 | 新增 | 解除 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 117830 | 1948 | 54 | 567 | 5867 | 118 | 18599 | 18599 |
| B | 150756 | 1479 | 53 | 533 | 6410 | 89 | 33711 | 785 |
| P | 117830 | 1269 | 54 | 496 | 5943 | 86 | 0 | 0 |
| B40 | 121512 | 989 | 53 | 448 | 6054 | 72 | 14002 | 10320 |
| C20 | 121027 | 1018 | 53 | 450 | 6025 | 72 | 14145 | 10948 |
| R20 | 121701 | 1007 | 53 | 446 | 6014 | 72 | 14629 | 10758 |
| D20 | 121452 | 1122 | 53 | 470 | 6114 | 85 | 14191 | 10569 |
| H20 | 120465 | 1025 | 53 | 459 | 6051 | 73 | 13968 | 11333 |
| V20 | 121712 | 1021 | 53 | 455 | 6028 | 73 | 14965 | 11083 |
| Cflip | 121954 | 1000 | 53 | 449 | 6069 | 74 | 14812 | 10688 |
| Bcal | 120087 | 1205 | 53 | 484 | 6000 | 86 | 6447 | 4190 |

[配对风险](../results/complementary_phases/normal-v1/development/risk.json)按类内整件同步重抽 10000 次，seed 420122，历史权重逐项相同。十类等权、线性分位，不以合计数直接算宏差。按未舍入值判定。

- C20 共 1018 域，低于 1396。比 P 少 251 域，但报警面积多 3197 像素，最大域也更大。
- 像素报警率差 +0.008984 个百分点，95% 区间 [−0.006704, +0.029648]，上界低于 +0.10。
- 物件报警率差 −1.666667 个百分点，95% 区间 [−5, 0]，上界低于 +5。相对 P 无新增报警件，解除 1 件。
- 先聚合后取比。E_C/E_R 为 0.76910，95% 区间 [0.76558, 0.77236]。E_C/[(E_H+E_V)/2] 为 0.64772，区间 [0.64135, 0.65403]。M_C/M_B 为 0.19645，区间 [0.18991, 0.20300]。校正区间见同表。正常参照误差较小，不足以判断真实缺陷定位增益。保留 P，不据此换方法。

### CPU 独立复核与局限

在完整历史、LF 检出和上述 Python 3.11 环境实跑 `python -B -m tools.attribution.normal019 audit development`，四段 PASS 0，E3 NOT_RUN。四个本机封印与提交文件 SHA-256 一致。公开表可复核匹配、预算、逐视角汇总、P 回归、权重生成及风险区间。重建原始距离、分位阈值、连通域或独立核实输入摘要仍需私有正常归档。原始分数、重抽权重与日志留本机。

另在 Windows Python 3.13 尝试 CPU 审计，浮点 sum 的逐位比较未通过。360 族中最优代价 128 项、次优 113 项尾数不同，最大差 1.0843e−19 以内，最优配对及并列数差异均为零。显式从左到右累加后四项差异均为零。正式验封沿用冻结 Python 3.11，未放宽标准、修改生产实现或重跑阶段。

以下为历史记录，阶段权限以本轮授权为准。

## E0 v5 · 零高度段稳定积分

[授权范围](https://github.com/xinnan369/anomaly/issues/62#issuecomment-7886677617) · [第四次验收](https://github.com/xinnan369/anomaly/pull/63#pullrequestreview-6429973541) · [预登记及勘误](../instructions/TASK-019-E0-STABLE.md) · [草稿 PR #63](https://github.com/xinnan369/anomaly/pull/63)

**CUDA 稳定路径合成验证通过，CPU 对照合成验证通过。官方兼容性仍为 BLOCKED_IMPLEMENTATION。** 本次只验证 E0 评分实现，等待 [PR #63](https://github.com/xinnan369/anomaly/pull/63) 独立验收。release_authorized=false，真实 fit、calibration、development、E3 全部 NOT_RUN。

### 执行顺序与来源

1. 从 v4 归档 `da19cca4f88fd93790dab1133e26360ae71671bb` 冻结 [v5 首次规则](../results/complementary_phases/e0-stable-v5/freeze-v5.json) 至 `4eed16c23252c11d7a3fe25f85ce610c617f76bb`。先复算 32 条历史数组，不重采 v4。Windows 辅助检查最初因缺少 Unix resource 模块未启动，已将环境依赖限定到采集入口，无安装。
2. [首次采集](../results/complementary_phases/e0-stable-v5/initial/receipt.json) 45 项检查通过，177.63 秒，退出 1。手算源码行号错一行，301 是断言，除法在 302。首次记录的 trace.site 由错误偏移推断，实际 warnings 始终指向 302。四个 ramp 及两个对照各在第一次 NaN 处拒绝，未修正任何调用。主矩阵 84 次、对照 6 次，该次计数不并入下表。完整保留[原始明细](../results/complementary_phases/e0-stable-v5/initial/calls.json)。
3. 对照固定源按唯一除法语句定位，新增错行拒绝测试。将首次证据一并绑定到 [48 项重新冻结配置](../results/complementary_phases/e0-stable-v5/freeze-v5-source.json)，生产提交 `32c51bb103f83c9a115104a74666b8534960ed1e`。在另一独立干净工作树只做一次纠错采集。输入、阈值、容差及数学规则未变。

### 逐格与逐次复核

[调用记录](../results/complementary_phases/e0-stable-v5/calls.json)的 rows 按 key、device 标识。在 calls 中按方法名和抽样序号查 tag。原样为 0，分层重抽为 1。每条含原始 .30、警告、调用帧、截断段、触发状态、积分与汇总直方图摘要。逐件直方图在同一行的 hist 中共享，每个槽位均重新调用真实累计器并检查数组相同。原始 .30 非有限时差值为空。.05 始终是相同直方图的历史 p2_metrics 积分，无官方 .05。

| 边长 | 输入 | 后端 | 官方 .30 | 稳定 .30 | 历史 .05 | 修正次数 / 调用 |
|---|---|---|---:|---:|---:|---:|
| 16 | ramp | CPU | NaN | 0 | 0 | 20/20 |
| 16 | ramp | CUDA | NaN | 0 | 0 | 20/20 |
| 16 | strong | CPU | 1 | 1 | 1.0000000000000002 | 0/20 |
| 16 | strong | CUDA | 1 | 1 | 1.0000000000000002 | 0/20 |
| 224 | ramp | CPU | NaN | 0 | 0 | 20/20 |
| 224 | ramp | CUDA | NaN | 0 | 0 | 20/20 |
| 224 | strong | CPU | 0.9964505073287376 | 0.9964505073287376 | 0.9787030439724276 | 0/20 |
| 224 | strong | CUDA | 0.9964465590610277 | 0.9964465590610277 | 0.9786793543661676 | 0/20 |

两后端各 4 格实跑，官方各 2 通过、2 失败，稳定各 4 通过、0 失败，未运行均为 0。主矩阵 8 格共 80 个方法槽位、160 次实际 .30 调用，触发 4 格、40 槽、80 次。strong 原值与 v4 相同，零触发，所有有限官方值与稳定值差均为 0。独立积分最大差 .30 为 3.33e-16，.05 为 2.22e-16。各格 10 个槽位共用同一封印合成图，逐槽复核原样和一次分层重抽的 AP、.30、.05。封印前后相同，各层仅一件使主矩阵权重恒为 [1,1]。

### 触发与拒绝

CUDA 使用 iterative_cuda，CPU 对照使用 iterative，固定 50 箱含两端共 52 项，不裁剪、不重新归一化。依据原库 weighted_roc 及前缀质量复核截断相邻点。捕获冻结源码 `adeval.mem_effic._trapezoid_intep` 的返回帧和实际警告。只允许一条来自 mem_effic.py 第 302 行的无效标量除法警告。输入、权重及直方图有限非负，正负质量均正，曲线单调，跨 .30 段宽为正，两个高度精确为零，分母为零，比例为 NaN，且其余积分和插值比例有效才触发。224 CUDA ramp 的总面积减两侧面积残差约 1.11e-16，原样记录。面积接近零本身不授予修正资格。

令 w=x₁−x₀，d=clip(.30−x₀,0,w)。修正只重算截断段贡献 d·[y₀+(y₁−y₀)d/(2w)]，加到官方已累计的 lo 再除以 .30。零宽段无贡献，空质量仍未定义。有限原值直接保留并与独立积分对照，绝对容差 1e−10。拒绝极小正高度、缺证、错行、多个警告、其他非有限值和超差原值。

### 非恒等分层重抽

每设备两件正常、两件异常，类级边界固定。[1,1,1,1] 为原样，另两组保持分层总数均为 2。逐件统计加权与独立重建重复物件直方图的两档结果、触发状态均相同。下表每格依次列官方 .30、稳定 .30、历史 .05。

| 权重 | CUDA | CPU | 是否触发 |
|---|---|---|---|
| [1,1,1,1] | 2/3、2/3、2/3 | 0.5、0.5、0.5 | 否 |
| [2,0,2,0] | NaN、0、0 | NaN、0、0 | 是 |
| [0,2,0,2] | 1、1、1 | 1、1、1 | 否 |

非恒等对照另有 12 次调用、4 次触发。连同主矩阵，纠错采集的两个评分部分共 172 次官方调用、84 次 NaN、84 次有证据的修正，88 次保留有限值。测试进程和首次采集不计入。原样 CPU 与 CUDA 结果不同，保留端点的后端差异。

### 自检与资源

纠错采集从 2026-12-20 12:40:41 UTC 开始，外层耗时 312.89 秒，峰值子进程 RSS 822,673,408 字节，CUDA allocated 峰值 4,972,544 字节，可用空间约 249.36 GiB。原生 JSON 共 324,193 字节。29 项既有 unittest、4 项数学检查、13 项新增检查全部通过。三组测试和 v4 归档审计分别退出 0/0/0/0，采集与独立复核均退出 0。Windows 只读复核使用 Python 3.13 及 NumPy，通过原始输入、逐件权重与前缀质量重建判决。

使用已安装 WSL2 Ubuntu 22.04 环境，Python 3.11.11、PyTorch 2.2.2+cu121、ADEval 1.1.0、NumPy 1.26.4、SciPy 1.13.0，RTX 3090。OMP 和 OpenBLAS 单线程，种子 420190。预登记确定性输入与配对权重。WSL 通过本机 Windows Git 核验历史对象，可信路径仅限独立工作树。未访问私有实验资产、真实尝试目录或测试标签。无实验下载、安装、训练或模型前向。P、C20 及 20 张预算不变。

[测试与命令](../results/complementary_phases/e0-stable-v5/validation.json) · [资源记录](../results/complementary_phases/e0-stable-v5/execution.json) · [回执](../results/complementary_phases/e0-stable-v5/receipt.json) · [独立汇总](../results/complementary_phases/e0-stable-v5/audit.json)

生产命令仅作记录，E0_OUTPUT 和 TMPDIR 位于仓外新目录。无需再次采集。

```sh
python -B -m tools.attribution.stable_e0 collect --output "$E0_OUTPUT"
```

只读复核命令，在有完整 Git 历史和 NumPy 的归档仓库根目录运行。

```sh
python -B -m tools.attribution.stable_e0 audit
```

| 文件 | LF SHA-256 |
|---|---|
| stable_e0.py | `632c95646958a21e9e3a61cb378fcb4da09f8286d5c086c8556656c7e8b721c7` |
| test_stable_e0.py | `f19810f00b546ec899f7820adefe07c5cebebdaf6b7ade737f1cd526a10de648` |
| freeze-v5-source.json | `74dfabc4f46fc832170c366c3f7231632e5b29bf55fd1c73115ca9b7b4365bd8` |
| calls.json | `9ee515dae5b51fc228d2fe4d4673eee3d7e04a83da19dd5f9bde7391b460d0bb` |
| validation.json | `ebb9c1b121d03ee8c2b3af8a5941e0acd2d5adcf26941d4fb5ce9a0ecef0714e` |
| receipt.json | `29c159f249ae14a8572e0f360ff698542c2571356fb43589caa69ebe371ff0b0` |
| execution.json | `e4727c6f7947bb8c2a609dc75be4de0715276ef029f583399049c51b76e0b590` |
| audit.json | `9dd9a64c8c9f738b86497123398e7b09b30736ea8b5799ac2b34caf8edb9a1e0` |

### 可比性及建议

建议下一轮由独立审查者考虑仅批准固定 CUDA 稳定路径用于受控回放。原先有限的 CUDA 同直方图结果可比。原库 NaN 的记录必须同时保留官方缺值、稳定值与触发证据，不与历史官方有限结果混列。CPU 不可替代 CUDA。真实回放需另行授权并逐次检查，不满足条件即阻塞，未定义项不删除。合成样例不能证明真实数据上的触发率、方差或 C20 收益。

以下为先前归档，保留 v4 原判。

## E0 评价接口 v4（2026-12-20）

[本轮授权](https://github.com/xinnan369/anomaly/issues/62#issuecomment-7883423546) · [第三次验收](https://github.com/xinnan369/anomaly/pull/63#pullrequestreview-6429024444) · [协议](../instructions/TASK-019-E0-INTERFACE.md) · [草稿 PR #63](https://github.com/xinnan369/anomaly/pull/63)

**BLOCKED_IMPLEMENTATION，等待独立验收。** 三条路径各实跑 8 格，未运行均为 0。original 通过 2、失败 6。revision 从 v3 的 0 格通过增至 4 格通过、4 格失败。独立几何候选通过 8、失败 0。官方 ramp 仍返回 NaN，不能放行。

以 `1871da9d0daf3b8e5953483f26e48d0702267868` 为起点，独立工作树固定在 [生产提交 aba93c7](https://github.com/xinnan369/anomaly/commit/aba93c7e6d63ac225fcea7a091d605f279ffd505)。[冻结配置](../results/complementary_phases/e0-interface-v4/freeze-v4.json) LF SHA-256 为 `e0099862e9da6717207dc7a72e2bf8ac374329ed22c522d5f255a8502d376e55`。旧版回执及其源码由历史提交复核，未覆盖。真实 fit、calibration、development、E3 均 NOT_RUN，保留 P，`release_authorized=false`。本轮未读取私有实验数据、真实尝试目录、测试标签或图像，未安装、下载、训练或运行模型。

### 八格实测

[逐件直方图、环境和逐格首错](../results/complementary_phases/e0-interface-v4/metrics.json) · [回执](../results/complementary_phases/e0-interface-v4/receipt.json) · [独立核对](../results/complementary_phases/e0-interface-v4/audit.json)

| 边长 | 输入 | 设备 | original .30 | revision .30 | 候选 .30 / .05 |
|---|---|---|---|---|---|
| 16 | ramp | CPU | 缺值 FAIL | NaN FAIL | 0 / 0 |
| 16 | ramp | CUDA | NaN FAIL | NaN FAIL | 0 / 0 |
| 16 | strong | CPU | 缺值 FAIL | 1 PASS | 1 / 1 |
| 16 | strong | CUDA | 1 PASS | 1 PASS | 1 / 1 |
| 224 | ramp | CPU | 缺值 FAIL | NaN FAIL | 0 / 0 |
| 224 | ramp | CUDA | NaN FAIL | NaN FAIL | 0 / 0 |
| 224 | strong | CPU | 缺值 FAIL | 0.9964505073287376 PASS | 0.996450507328738 / 0.978703043972427 |
| 224 | strong | CUDA | 0.9964465590610277 PASS | 0.9964465590610277 PASS | 0.996446559061028 / 0.978679354366168 |

原始、修订列均列官方 .30。缺值代表返回前抛错，NaN 保留原库非有限值。候选列在修订路径的同一逐件直方图上独立复算 .30 和 .05，与历史规则核对。它只检验面积，不代替官方结果，也不能作为正式评价。原始 CPU 仍在 torch.histogram 因 float 输入与 double 输出不匹配失败。各格误差及有限性见 metrics.json，未定义误差为 null。

### 三处接口诊断

1. **52 项与端点。** ADEval 1.1.0 的 CUDA `_histogram_bins` 使用 [1,50] 存放 50 个 torch.histc 箱，索引 0 记低于下界，51 记大于等于上界。官方先正向累计至 0…50，再从含全部 52 项的总量减去前缀。逆向等价表示从 51 起累计到 1，得到 51 个顶点和 50 段。0 参与分母，51 决定首点。两套独立校验和向量积分均拒绝未知长度。未把首点连回原点，未裁尾、重分箱或改变分母。

   v3 的 16 条数组先按历史 p2_metrics 和独立实现交叉复算。16 strong 两档均约 1，224 strong 分别为 0.996446559061028 和 0.978679354366168，两组 ramp 均为零。每格最大值唯一，上界加 1e-9 后转 float32 等于最大值。CUDA histc 右端包含最大值，额外的 greater_equal 也命中它。ramp 最大值在背景，使背景总量从 6,114 / 1,204,194 各增加 1。strong 最大值在 30 像素连通域内，末项多计一个 float32 的 1/30，合计约 1.03333339。CPU 的 np.histogram 用扩展边界将右端分到一个箱。保留库间差异，不用 CPU 数值替换 CUDA 历史。
2. **CPU 设备。** v3 的最小复现见 `v3_cpu_probe`。iterative_cuda 构造时将统计缓冲区固定在 cuda:0。CPU float64 分数、uint8 掩码和 float32 权重生成 CPU double 临时直方图，首次混用发生在 `self.pos_stat.add_(hist_pos)`。修订入口显式调用官方 adeval.iterative.EvalAccumulator 的 NumPy 路径，CUDA 继续使用 iterative_cuda。逐件与全量缓冲、临时数组及源码模块摘要见回执。新增 CPU 子进程设置 CUDA_VISIBLE_DEVICES 为空，并检查 CUDA 未初始化。
3. **零面积。** 当 .30 两侧 PRO 均为零时，横向插值分母仍为正，但官方 `_trapezoid_intep` 的 `rect_ratio = y1 / (y1 + 0.5*(y2-y1))` 首次出现 0/0。正确区分这三种情况需要保留原 NaN。候选在分母质量均正且段宽 w>0 时，用 d=clip(L−x₀,0,w) 积分，每段贡献 d·[y₀+(y₁−y₀)d/(2w)]，求和除以 L。零高度段合法贡献 0，零宽段跳过，缺任一类质量则未定义，审计拒绝。没有通用 NaN 替换。

以下四格的左右高度和矩形比例分母均为 0。横轴两端为官方 weighted_roc 的 FPR，宽度均为正。四格均有正负质量。

| ramp | 左端 | 右端 | 宽度 |
|---|---:|---:|---:|
| 16 CPU | 0.281485116 | 0.301439320 | 0.019954203 |
| 16 CUDA | 0.281602617 | 0.301553557 | 0.019950940 |
| 224 CPU | 0.280007208 | 0.300007308 | 0.020000100 |
| 224 CUDA | 0.280007806 | 0.300007889 | 0.020000083 |

### 评分链路与限制

修订路径 4 个 strong 格完成预测文件双 SHA-256 封印核对、evaluate_class、官方累计、两档截断、重抽和汇总。各自与该后端官方 .30 的最大绝对差为 3.33e-16。每格十个方法槽位共用同一合成图，每个正常与异常层各一件，原样和一次配对重抽均为 [1,1]。审计重建输入、掩码、封印、AP 和两档积分，逐槽位核对。这里只验证接口，不能推断抽样方差或方法效果。4 个 ramp 格均在 official_parity 停止，未进入封印、evaluate_class、重抽或汇总。

CUDA 四格的 16 条数组和官方原值与 v3 逐项相同。224 strong 的官方 .30 在 CPU 比 CUDA 高约 3.9483e-6，超过 1e-10，单后端一致不代表跨后端等价。建议保留历史 CUDA 口径，CPU 仅作对照。是否允许零面积分段候选须另行裁决。未更改正式评价定义，不再重复运行相同配置。

### 复核

[命令、测试与资源](../results/complementary_phases/e0-interface-v4/validation.json) · [外层进程](../results/complementary_phases/e0-interface-v4/execution.json)

WSL2 Ubuntu 22.04，RTX 3090，Python 3.11.11、PyTorch 2.2.2+cu121、CUDA 12.1、ADEval 1.1.0、NumPy 1.26.4、SciPy 1.13.0。使用 Windows Git 读取历史，E 盘工作树所有权例外仅限本次命令。配置种子 420190，合成输入确定，OMP、OpenBLAS 单线程。UTC 08:42:07 开始，耗时 227.59 秒，峰值子进程 RSS 776,421,376 字节，CUDA allocated 5,425,664 字节，余盘约 250.36 GiB。三个原生 JSON 共 87,170 字节。

历史 35/23/27 项和本轮 32 项绑定一致。原 28 项保留测试逻辑并适配夹具形状与 CPU 类型，新增 5 项，33/33 通过。开发自测最初有两项把 NumPy 标量传给 JSON 审计器，改用列表后通过，未放宽校验。29 项 unittest、4 项数学测试、历史复核、官方矩阵退出码 0/0/0/1，采集退出 1，归档审计退出 0。另用内存副本篡改 NaN、汇总、直方图长度、双封印、插值分母与候选面积，均被拒绝。

在包含完整 Git 历史和 NumPy 的归档工作树根目录，只读复核命令如下。退出 0 表示证据自洽。历史版本的脚本须在各自的归档提交使用。

```sh
python -B -m tools.attribution.phase_revision audit
```

本轮采集命令如下，仅供审查。运行时已在冻结生产提交检查清洁状态，E0_OUTPUT 指向全新仓外目录，TMPDIR 也在仓外。当前按停止条件不重复采集。

```sh
python -B -m tools.attribution.phase_collect --output "$E0_OUTPUT"
```

以下历史记录保留原结论。

## E0 官方 ADEval 八组复验（2026-12-20）

**BLOCKED_IMPLEMENTATION，等待 [草稿 PR #63](https://github.com/xinnan369/anomaly/pull/63) 独立验收。**
按 [八组复验指令](https://github.com/xinnan369/anomaly/issues/62#issuecomment-7882675967)，以 `781c28e5e4c1559d677b2af383c822bdd3bb2ec0` 为归档起点。
此前两轮未运行的矩阵原样保留。本轮 original 实跑 8、通过 2、失败 6、未运行 0。revision 实跑 8、通过 0、失败 8、未运行 0。
仅使用合成输入。未访问私有资产、真实尝试目录或测试数据，无安装、网络探测或实验下载。fit、calibration、development、E3 均 NOT_RUN。P 保留，`release_authorized=false`。

### 逐格结果

表中数字为 ADEval 官方 .30 原值，数字均有限，NaN 为原回执的非有限字符串 `"nan"`，缺值表示抛错前未返回。A、B、C、D 对应下方首错。
[八格原始明细与警告](../results/complementary_phases/e0-official-v3/metrics.json) · [原生回执](../results/complementary_phases/e0-official-v3/receipt.json) · [新归档独立复算](../results/complementary_phases/e0-official-v3/audit.json)

| 边长 | 输入 | 设备 | original .30 / 状态 | revision .30 / 状态 |
|---|---|---|---|---|
| 16 | ramp | CPU | 缺值 FAIL A | 缺值 FAIL B |
| 16 | ramp | CUDA | NaN FAIL C | NaN FAIL D |
| 16 | strong | CPU | 缺值 FAIL A | 缺值 FAIL B |
| 16 | strong | CUDA | 1.0 PASS | 1.0 FAIL D |
| 224 | ramp | CPU | 缺值 FAIL A | 缺值 FAIL B |
| 224 | ramp | CUDA | NaN FAIL C | NaN FAIL D |
| 224 | strong | CPU | 缺值 FAIL A | 缺值 FAIL B |
| 224 | strong | CUDA | 0.9964465590610277 PASS | 0.9964465590610277 FAIL D |

- A  原始 CPU 在 torch.histogram 处报 float 输入与 double 直方图不匹配。
- B  修订 CPU 使用 float64，首错变为 cuda:0 与 cpu 张量混用。两条 CPU 路径均无官方值或完整逐件直方图。
- C  原始 CUDA ramp 返回 NaN，触发 ADEval curve integral mismatch。保留除法警告，未作置零处理。
- D  修订 CUDA 保留 float32。四格各留存两件的正负加权直方图，共 16 条 float64 数组。设定 nstrips=50，实际每条 52 项，冻结独立积分要求 51 项，首先报 invalid 50-bin ADEval histogram。即使 strong 官方值有限，也未通过。此处只定位到接口不匹配，未据此断定 ramp NaN 的根因。

所有修订格的 .30/.05 独立积分及误差、官方 .30 绝对误差均不可得。独立复核对四格已存直方图逐一尝试两个上限，均因形状被拒。未裁剪、改箱、放宽 1e-10 容差或插补。预测封印、evaluate_class、重抽均未到达，完成数各为 0。原始路径只记录官方值和原有一致性检查结论，不输出两档独立积分明细。合成回归中的模拟数值不进入此表。

### 环境、预算与复核

在独立干净工作树执行生产提交 `6b704cff22da003b58e1acd49a4b80a5e19cdf50`，输出指向全新仓外目录。WSL2 Ubuntu 22.04，RTX 3090，Python 3.11.11，PyTorch 2.2.2+cu121，CUDA 12.1，ADEval 1.1.0，NumPy 1.26.4，SciPy 1.13.0。配置种子 420190，矩阵采用确定性输入，OMP 与 OpenBLAS 单线程。WSL 通过本机 Windows Git 读取工作树和历史对象。

```sh
python -B -m tools.attribution.phase_collect --output "$E0_OUTPUT"
```

[命令及测试](../results/complementary_phases/e0-official-v3/validation.json)依次为 unittest 24 项、数学 4 项、历史复核、官方矩阵，退出码 0/0/0/1。[外层命令](../results/complementary_phases/e0-official-v3/execution.json)退出 1，UTC 07:37:13 启动，耗时 166.26 秒，子进程峰值 RSS 798,527,488 字节，矩阵 CUDA allocated 峰值 6,027,776 字节。采集前后可用空间约 251.35 GiB，三个 JSON 共 32,497 字节。未触及 30 GiB 余盘、4 小时、8 GiB RSS、8 GiB allocated 或 20 GiB 输出限制。

[复核脚本](../results/complementary_phases/e0-official-v3/verify.py)以本目录新回执为准。核对历史 35、23 和生产 27 项绑定、冻结配置、输入与掩码摘要、版本、逐格首错、资源、退出码和输出哈希。旧矩阵只用于核对固定输入摘要。归档分支根目录执行以下命令，退出 0 仅表示阻塞记录自洽。

```sh
python -B results/complementary_phases/e0-official-v3/verify.py
```

[两组反例重放](../results/complementary_phases/e0-official-v3/counterexamples.json)使用 [counterexamples.py](../results/complementary_phases/e0-official-v3/counterexamples.py)。从 b494ca3 和 6b704cf 两个独立工作树根目录分别运行 `python -B "$COUNTEREXAMPLES"`，变量指向归档脚本绝对路径，TMPDIR 在仓外。两次脚本退出均为 0。只在临时合成副本中重算摘要或封印。旧版误收八格不可用却声明 PASS 的回执，修订版拒绝 matrix verdict。逐件 20/10 伪报 10/10 时，旧版审计及虚拟前序检查均接受，修订版均拒绝 domains_c。改回 20/10 后均确认 STOP_DEV_FRAGMENTATION，禁止后继。未创建虚拟 test 目录。

以下为历史记录，保留当时的测量与判决。

## 第二轮 E0 整改（2026-12-20）

**28/28 项合成和工程检查通过。官方库实跑 0/8，仍为 BLOCKED_RESOURCE。**
本轮没有验证 ADEval 故障是否解除。历史 BLOCKED_IMPLEMENTATION 保留。
release_authorized=false，真实 fit、calibration、development、E3 全部 NOT_RUN。
维持历史 P，尚无 C20 真实结果。等待 [#63](https://github.com/xinnan369/anomaly/pull/63) 独立验收。

[执行范围](../instructions/TASK-019-E0-AUDIT.md) · [第二次验收](https://github.com/xinnan369/anomaly/pull/63#pullrequestreview-6428808575) ·
[版本配置](../results/complementary_phases/e0-audit/freeze-v3.json) · [回执](../results/complementary_phases/e0-audit/receipt.json) ·
[检查明细](../results/complementary_phases/e0-audit/validation.json) · [八格明细](../results/complementary_phases/e0-audit/metrics.json)

### 反例与复核

| 合成或副本输入 | 起点 b494ca3 | 修订提交 6b704cf |
|---|---|---|
| 八格 UNAVAILABLE，命令退出 0/0/0/1，修改汇总和摘要声称通过 | 审计接受 PASS，真实入口仍关闭 | 从八格、版本、测量及退出码重算，拒绝矛盾。原样阻塞可核实 |
| 逐件域数合计 20/10，汇总 10/10，封印自洽 | 上轮审查复现开发 PASS，虚拟前序检查通过 | 审计拒绝，虚拟入口在创建 test 目录及接收标签前拒绝。恢复一致的 20/10 后可归档 STOP_DEV_FRAGMENTATION，继续禁止进入 test |
| 测试机制 ER 的普通区间点值改为 9，更新封印 | 旧审计缺少跨表核对 | 完整虚拟流程先通过，再拒绝重新封印的冲突记录 |

评价库审计将 original 与 revision 分列。通过的修订格须有设备、版本、精度、官方 .30 有限结果、逐件直方图、预测封印及配对重抽证据。独立积分重算 .30/.05。单元测试中的模拟成功样例仅用于检查裁决代码，不能证明官方库可用。
阶段审计核对物件顺序、角色、误差、域数、重抽区间、固定召回、tiny 和邻近误报，再校对 exit、seal 与最终裁决。小表可复算风险和机制比值。实际 Pixel AP、AUPRO 及其完整重抽仍需原始分数、标签或区域统计。

### 版本与运行

原始和上轮分别按历史快照复核 35、23 项。以 `b494ca3730c9c03cd1f17771f4f9d67391411704` 为父提交，先创建 [修订提交](https://github.com/xinnan369/anomaly/commit/6b704cff22da003b58e1acd49a4b80a5e19cdf50) `6b704cff22da003b58e1acd49a4b80a5e19cdf50`，绑定 27 项，配置 LF SHA-256 为 `be3de5d83eeeaf6d0985522b6dd908c59faaa25ab23a6d1071f1cec710356269`，再单独归档。
本次使用隔离的干净源码快照。环境中没有完整仓库对象库，通过 GitHub 核对逐提交关系及文件内容，历史相关测试使用只读适配器将 Git 查询映射到对应快照。适配器仅用于本次审查环境，验证明细中的 `../read_history.py` 不属于仓库。其余测试、矩阵与判决调用提交中的代码。上表第一个旧版反例另用起点副本重现，第二个旧版结果引自上轮验收。

Python 3.12.16、NumPy 2.3.5、SciPy 1.17.0，种子 420190，OMP 和 OpenBLAS 单线程。24 项 unittest、4 项数学检查、历史核对、官方矩阵的退出码依次为 0、0、0、1。总耗时 81.78 秒，子进程峰值 RSS 195.13 MiB，捕获输出 8,372 字节。卷余量约 18.31 GiB，低于 30 GiB，缺少 PyTorch 和 ADEval。无 CUDA 实测值。未安装、下载实验资源、打开私有资产或运行真实阶段。

在含历史对象的完整仓库，核对已有历史环境、CUDA 与余盘后，使用独立干净工作树和全新仓外输出目录进行同版合成复验。以下两个环境变量分别指定尚不存在的工作树和证据目录。命令不安装依赖。

```sh
git worktree add --detach "$E0_WORKTREE" 6b704cff22da003b58e1acd49a4b80a5e19cdf50
(cd "$E0_WORKTREE" && python -B -m tools.attribution.phase_collect --output "$E0_OUTPUT")
```

在包含本轮归档的提交上运行 `python -B -m tools.attribution.phase_audit` 核对回执。审计程序正常退出仅表示归档内部一致，须另看 current 和 launch_eligible。任何结果均停在 E0。

## E0 整改及合成复验（2026-12-20）

**已修复 E0 安全入口与判决逻辑；真实库兼容性未通过资格复核。**
本次证据状态 `BLOCKED_RESOURCE`；云端没有已装 PyTorch/ADEval，Windows 的历史 WSL
入口此次返回 `E_ACCESSDENIED`，无本次 CPU 或 CUDA 官方库复验结果。历史
`BLOCKED_IMPLEMENTATION` 未被新的 PASS 推翻。**release_authorized=false，
真实 fit/calibration/development/E3 均 NOT_RUN。** 保留 P，不合并、不启动 TASK-020。

[整改授权](https://github.com/xinnan369/anomaly/issues/62#issuecomment-7881918273) ·
[前次独立验收](https://github.com/xinnan369/anomaly/pull/63#pullrequestreview-6428737068) ·
[修订冻结配置](../results/complementary_phases/e0-revision/freeze-v2.json) ·
[版本回执](../results/complementary_phases/e0-revision/receipt.json) ·
[测试结果](../results/complementary_phases/e0-revision/validation.json) ·
[八格记录](../results/complementary_phases/e0-revision/metrics.json)

- 起点 `0e4a5dfab64a002fe0b3b607e59506a643ba1092`；父线 `131fcf3ef11bfa496f952c6f71b05823675a2643`；
  修订生产者 `f2a89be84040fe33d117ee6e7dd4d0038d6b29e3`。按起点 Git 树重算 35/35 项，旧配置 LF
  SHA-256 保持 `7c845f9f14f750fe74a3aecac249a7f0539aced0adb24c530430663380056b09`。
  原登记协议、云端回执和两份本机回执仍为原字节。旧审计代码的[起点快照](https://github.com/xinnan369/anomaly/blob/0e4a5dfab64a002fe0b3b607e59506a643ba1092/results/complementary_phases/audit_e0.py)
  保留，当前对应脚本的私有读取入口已禁用。
- `phase_run.py` 封住 CLI、`run/gate`、`Archive`、文件验证以及旧 E0 入口；
  未设置可解锁真实的参数、环境变量或自签 PASS。复现“登记 PASS + 补充失败 + 无授权”
  旧版返回成功。修订后在触及私有路径或创建真实 attempt 之前拒绝。
  虚拟阶段验证缺件、错序、摘要篡改、前序失败、重复启动和路径隔离。
- `phase_revised_metrics.py` 明示 CPU double / CUDA float32 候选入口，保留冻结
  50 箱、官方原始 .30、float32 分数及布尔掩码。用逐段独立积分复核 .30/.05，
  区分无有效正负分母与有限且截断面积为零。官方非有限仍失败，不做
  `nan_to_num`，不改容差。8 格输入以原斜坡/强信号及掩码生成并记录摘要；
  本次 8/8 均标未具备运行条件，不把常数直方图夹具列为生产通过。
- `phase_stats.py` 先判全部主检验与护栏是否定义，再依次判 AP、留九类、
  非劣、机制、护栏。复测 0.21 点/留九类 0.03 点为
  `LIMITED_SINGLE_CATEGORY`；0.19 点但 tiny 未定义为 `INCONCLUSIVE`。
  晋级四项单列，不自动替换 P。
- `phase_diagnostics.py` 与虚拟评分链在逐类封存并核对预测摘要后才读取合成
  标签和 O 相位分组（fit P99 higher；7 倍展开）。记录 0–3 灯分母和命中、
  7px 边界和 B40 最高 1%（阈值并列整组）、正像素/背景误差、
  Cflip−B、等预算对照及 B40 增益保留率。验证诊断数据不反馈至 20 张切片推断。
  `phase_audit.py` / `phase_revision.py` 按版本绑定输入、退出、证据与提交；
  从虚拟逐件表和配对权重复算风险与机制区间，篡改例被拒。像素 AP/AUPRO 及其
  重抽仍需像素/区域资产，不能从这些小表重建。

| 项目 | 旧起点回归 | 修订、干净提交 |
|---|---|---|
| 数学、统计、评分、虚拟流程 | 11/11 | 对应 11/11；留九类优先级的一条旧预期按补充协议调整 |
| 新增检查 | 无 | 13/13（版本/拒绝 4，指标 4，诊断 2，判决及小表 3） |
| 已装官方累计器 | 历史回执：2/8 通过，4 个 CPU 类型冲突，2 个 CUDA 斜坡非有限 | 本次 0/8 已运行，8/8 UNAVAILABLE；不推断修订候选解决历史异常 |
| 四条复验命令退出 | 固定起点既有测试、数学均 0 | 0, 0, 0, 1；最后一项为真实库矩阵阻塞 |
| 云端资源 | 见历史回执 | 98.83 秒；子进程 RSS 峰值 194.88 MiB；捕获输出 7,936 字节；工作卷起止余盘 4.44/4.44 GiB，低于 30 GiB。无加速分配实测（null） |

Python 3.12.16、NumPy 2.3.5、SciPy 1.17.0，种子 420190。
完整命令和逐项输出索引见复验回执。预提交试运行曾发现 JSON 标量序列化及
配置元组往返不一致，已改用原生标量与 JSON 列表并在最新干净提交重跑。
没有启动真实 attempt，没有读取仓外私有正常分数、测试数据、标签、共用索引或
真实尝试目录；没有安装、实验下载、RGB 读取、前向、训练或重编码。
本次仅归档合成 E0，等待独立验收；不以未验证的修订候选替代历史官方结果。

## 历史：本机 E0 复核（2026-12-20）

**冻结入口 PASS，补充兼容性检查 BLOCKED_IMPLEMENTATION。** 入口只用合成数据检查流程。实际安装的评价库可导入，但冻结调用方式在合成输入上失败。本机资源门槛满足，评价接口仍阻塞，未放行后续阶段。真实 fit、calibration、development 和 E3 均为 NOT_RUN。保留 P，未产生 C20 结果。

[登记回执](../results/complementary_phases/e0.json) · [本机脱敏回执](../results/complementary_phases/e0-local.json) · [历史只读核查脚本](https://github.com/xinnan369/anomaly/blob/0e4a5dfab64a002fe0b3b607e59506a643ba1092/results/complementary_phases/audit_e0.py) · [原草稿 PR #63](https://github.com/xinnan369/anomaly/pull/63)

### 冻结与资源

- 原分支 `research/task-019-complementary-phases`，父线 `131fcf3ef11bfa496f952c6f71b05823675a2643`，实现 `9a4e5caa1ce5f78de3a707815dccb4fa1edb39b8`，本次执行起点 `985f774fdb73f46a9ddf981cdefa8d5dc74e9ccd`。入口执行前工作树干净。配置 LF SHA-256 为 `7c845f9f14f750fe74a3aecac249a7f0539aced0adb24c530430663380056b09`，35/35 项匹配。未改算法、种子 420190、20 张预算或判据。
- WSL2 Ubuntu 22.04 既有 Python 3.11.11、PyTorch 2.2.2+cu121、ADEval 1.1.0、NumPy 1.26.4、SciPy 1.13.0。与历史版本及锁文件核对。原工作树未动，WSL 用本机 Git for Windows 识别独立工作树。
- E 盘隔离输出卷在登记入口前后可用 251.84 / 251.84 GiB，均超过 30 GiB。只读核查还记录运行前后字节数。原入口单次运行 159.04 秒，外层命令含启动 181.91 秒，子进程峰值 RSS 535.98 MiB。原始日志与分数均留在本机。登记入口在本地 E0 目录留下 907 字节的尝试、日志与退出文件。
- 入口退出 0，统计 3 组、评分 2 组、虚拟流程 2 组、数学 4 组全部通过。虚拟流程走历史 PyTorch 像素读出，区域直方图仍使用 `virtual_histograms`。登记入口只检查 ADEval 能否被发现，未检查其真实累计器的数值兼容性。已核对原始测试日志摘要和仓外退出回执。

### 正常归档

|正常登记目录|物件|逐灯文件|原生图文件|通过校验的字节数|
|---|---:|---:|---:|---:|
|fit3|180|120|10|691,040,080|
|calibration3|60|120|10|230,453,200|
|development4|59|120|10|226,614,976|
|合计|299|360|30|1,148,108,256|

390/390 份归档均通过，未读取其他 attempt。上表为本机已有文件规模，实验下载量为零。补充检查耗时 63.10 秒，峰值 RSS 750.91 MiB，RTX 3090 峰值张量分配 4.75 MiB。

仅按 013 正常阶段白名单读取逐灯及原生 NPZ 字节流，核对 013 封印、014 输入登记、文件大小、SHA-256 与 ZIP 成员顺序。未解压或反序列化分数，不计算真实分数、拟合配对或重估阈值。此项验证文件可读与登记一致，不涵盖数组数值回归。核对正常物件角色不交叉、每类每视角的身份顺序、720 行历史分灯登记和 014 正常校准预算 103,456 像素。

冻结入口对仓库内公开绑定、封印及资产登记按字节计算摘要，含公开的测试登记文件。未解析测试明细，未打开仓外测试目录中的任何输入、共用私有索引、图像、目标或标签。历史回顾仅用公开的逐类汇总。上述访问说明依据入口、白名单和参数，未做全系统文件访问追踪。未下载实验资源、安装软件、运行模型前向或训练。

### 历史评价库的合成兼容性检查

[历史冻结入口](https://github.com/xinnan369/anomaly/blob/0e4a5dfab64a002fe0b3b607e59506a643ba1092/tools/attribution/phase_run.py)保存 FP32 图，调用 [历史 evaluate_class](https://github.com/xinnan369/anomaly/blob/0e4a5dfab64a002fe0b3b607e59506a643ba1092/tools/attribution/phase_evaluation.py) 时不指定设备，默认 CPU。[历史直方图](../tools/attribution/p2_metrics.py)使用 ADEval 的 `iterative_cuda.EvalAccumulator`。额外检查只调用这一底层接口，不调用真实阶段入口。

以两件、各 12 幅的确定性合成斜坡图，在第二件一个视角放置 6×5 的人工区域。强信号对照给该区域加 0.35。分别检查 16² 与 224² 两种尺寸。无随机选样。另用 32²、63² 常量输入核对 PyTorch 读出形状和数值，通过。

|接口|斜坡输入，两种尺寸|强信号，两种尺寸|
|---|---|---|
|默认 CPU|均出现输入 float 与直方图 double 的类型冲突|同一错误|
|RTX 3090 CUDA|原累计器返回非有限值，冻结一致性检查拒绝|通过，与积分重算的绝对差最大为 2.22×10⁻¹⁶|

CUDA 斜坡样例同时出现标量除法无效警告。ADEval 的截断梯形插值在两个端点高度均为零时存在 0/0 路径。该样例的重算积分为 0，原返回值为 NaN，未用 0 替换。此处只说明合成边界输入下的风险，无法推断真实数据的故障率。未改变默认设备、精度、积分或阈值。原生 PASS 回执只表达冻结入口通过，不能单独作为下阶段授权。需要独立复核评价接口后再决定是否另行授权。

### 本机命令

在仓库根使用已有环境。下列为本次执行的等价命令，省略本机绝对路径。第一条已执行一次，禁止对现有输出重跑。最后一条补充检查在发现兼容性阻塞时输出 JSON 并返回 1。

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PIP_NO_INDEX=1
CUDA_VISIBLE_DEVICES="" python -B -m tools.attribution.phase_run e0 --output "$E0_ROOT"
python -B -m tools.attribution.phase_audit
PYTHONPATH=. python -B results/complementary_phases/audit_e0.py --normal-root "$NORMAL_ROOT" --e0-root "$E0_ROOT"
```

本机回执另附外层退出、资源和复核脚本摘要。旧审计器仍读取原 `preflight.json`，返回的是下方历史阻塞状态。两份回执分别保留，未覆盖云端记录。

## 首次云端预检（历史记录）

**BLOCKED_RESOURCE / BLOCKED_ASSET，未到科学裁决。** 合成数学和阶段夹具验证通过；注册 E0 未获 PASS，真实 fit、calibration、development、E3 均 **NOT_RUN**。C20 逼近 B40 的精度和真实定位价值都未知。保留 TASK-014 的 P，不更换对照、参数或判决。不合并、不启动 TASK-020。

| 检查 | 结果 |
|---|---|
| 父线和权限 | 远端父线为 `131fcf3ef11bfa496f952c6f71b05823675a2643`。[#61 负责人研究验收](https://github.com/xinnan369/anomaly/pull/61#pullrequestreview-6427546371)只接受 TASK-018 归档及历史补充，保留 STOP_DEV_FRAGMENTATION / E3 NOT_RUN，非 GitHub 正式合并。|
| 数学及评分测试 | 四组数学测试覆盖 300 组小图、945 种完美配对、32 个方向、252 个平衡分配、逐灯遮蔽、实际四种尺寸、AP 可升可降。三组统计测试与两组评分测试通过。|
| 阶段端到端夹具 | 两组通过。十类 12 视角经过内部阶段入口、配对冻结、分阶段封印、严格阈值、预测摘要先于目标评分、统计与未定义裁决。回归覆盖摘要篡改、缺前序封印、重复启动和失败收据。测试只用合成数组及隔离目录，使用 NumPy 读出与替代 AUPRO 夹具后端，不是历史 PyTorch/ADEval 数值对齐的证据。|
| 云端真实运行前检查 | 临时卷约 4.7 GiB 可用，工作区约 19 GiB 可用，均低于 30 GiB 硬下限。未挂载已授权逐灯分数归档；也未找到既有 PyTorch/ADEval。未尝试安装。|
| Windows 检查 | 对注册正常归档 fit3/calibration3/development4 的只读路径检查返回访问拒绝，不能推断文件缺失或大小为零。不绕过访问限制。|
| 私有输入或新增实验 | 私有分数、测试明细、目标文件均未打开。无真实阶段启动回执；新增实验资源下载、RGB 读取、网络前向、训练、重编码均为零。GitHub 仓库操作不计为实验下载。|

## 历史数值回归

从父提交的公开逐类 AP 小表重新算得，A / B / P / B40 分别为
13.57390% / 15.59786% / 15.76569% / 15.92695%。B40−B 为 **+0.32909**
个百分点（9/10 类为正）；B40−P 只有 5/10 类为正。M1 四相位节点拼接
14.30604%，不等于四相位逆对齐平均；Bbal−B 为 −0.00207 点。宏 AP
既不是原始像素重算，也不是 C20 结果。P−A 的 **+2.19178** 点只属于
历史 TASK-014 已见十类 699 件，逐件报警面积恒等；不是 TASK-018 的 X，
也不是 TASK-019 的 C20。B40 仅为完整采样参照，不是真值或性能上界。

## 代码与复核口径

- `phase_math` 在 63² 网格做 FP64 原生对齐、确定性全枚举和冻结符号分配；
  C20 接收且只读取明确选中的 20 份切片。全相位读取仅是离线设计和参照评估，
  不可当成在线输入。推断 20 张、B40 40 张；699 件分别对应 167,760 和
  335,520 张编码等价预算。相对 B/P 没有降本保证；无实测在线时延。
- `phase_run` 区分虚拟和真实根、冻结输入及前序封印。用已登记的原生、
  逐灯分数及历史排序，不访问源 RGB 或模型；分开检查原生和像素回归。
  独立标签入口只在按类写入并核对预测摘要后开启。使用已登记文件名、
  大小、摘要、阶段和角色对照，不将补导出的小表替作私有分数。
- `phase_stats` 实现宏汇总、重抽区间、六主检验及护栏。`phase_evaluation`
  实现类内精确 AP、Bird/Car 独立点和首尾抽样复核，以及真正的历史 AUPRO
  依赖入口。公开小表不能独立重建像素 AP/AUPRO。真实资源和回归阈值、
  E3 ADEval 兼容性、完整能力与诊断覆盖仍待合规环境验证；夹具替代后端
  不能签发有资格进入真实 fit 的 E0 PASS。
- 已交付模块、测试、数学推导、冻结候选配置和框架无关的审计入口。未生成真实
  120 份设计、阈值、阶段小表、机制区间或资源测量；不以合成数字替代。
  当前交付是阻塞归档，不是完整的真实分阶段交付。

在仓库根复核（无模型或原始数据、零安装）：

```sh
python -B -m tools.attribution.phase_audit
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B -m unittest discover -s tests/attribution -p 'test_phase_*.py'
python -B - <<'PY'
import runpy
m = runpy.run_path("tests/attribution/test_phase_math.py")
for k in sorted(m):
    if k.startswith("test_"):
        m[k]()
PY
```

解除阻塞须在已有兼容运行环境中提供合规可读的阶段隔离分数归档及 30 GiB
可用输出空间，先完成真实资格 E0，不启动后续阶段或打开测试目标。若变更
任何登记输入、协议、或需要真实失败后的恢复，须另行授权。
