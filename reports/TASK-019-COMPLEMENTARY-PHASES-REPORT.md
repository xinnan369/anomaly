# TASK-019 · 多光照互补相位采样

[Issue #62](https://github.com/xinnan369/anomaly/issues/62) · [冻结协议](../instructions/TASK-019.md) · [结果索引](../results/complementary_phases/README.md) · [预查回执](../results/complementary_phases/preflight.json)

## 本机 E0 复核（2026-12-20）

**冻结入口 PASS，补充兼容性检查 BLOCKED_IMPLEMENTATION。** 入口只用合成数据检查流程。实际安装的评价库可导入，但冻结调用方式在合成输入上失败。本机资源门槛满足，评价接口仍阻塞，未放行后续阶段。真实 fit、calibration、development 和 E3 均为 NOT_RUN。保留 P，未产生 C20 结果。

[登记回执](../results/complementary_phases/e0.json) · [本机脱敏回执](../results/complementary_phases/e0-local.json) · [只读核查脚本](../results/complementary_phases/audit_e0.py) · [原草稿 PR #63](https://github.com/xinnan369/anomaly/pull/63)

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

[冻结入口](../tools/attribution/phase_run.py)保存 FP32 图，调用 [evaluate_class](../tools/attribution/phase_evaluation.py) 时不指定设备，默认 CPU。[历史直方图](../tools/attribution/p2_metrics.py)使用 ADEval 的 `iterative_cuda.EvalAccumulator`。额外检查只调用这一底层接口，不调用真实阶段入口。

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
