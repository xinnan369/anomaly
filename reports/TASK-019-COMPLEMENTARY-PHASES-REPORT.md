# TASK-019 · 多光照互补相位采样

[Issue #62](https://github.com/xinnan369/anomaly/issues/62) · [冻结协议](../instructions/TASK-019.md) · [结果索引](../results/complementary_phases/README.md) · [预查回执](../results/complementary_phases/preflight.json)

## 裁决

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
