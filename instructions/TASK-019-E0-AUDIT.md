## AUTHORIZED · TASK-019 E0 第二轮整改与官方库合成复验

依据 [第二次独立验收](https://github.com/xinnan369/anomaly/pull/63#pullrequestreview-6428808575)，在 [原草稿 PR #63](https://github.com/xinnan369/anomaly/pull/63) 继续。目标是让审计能从明细独立判定结果，复现并消除两处矛盾，再用已安装的历史评价库验证八组对照。**本轮只授权 E0，任何结果均停在 E0。** 沿用 [第一轮补充协议](https://github.com/xinnan369/anomaly/issues/62#issuecomment-7881918273) 的数据隔离、资源限制和禁令。保留 P、C20、20 张预算、种子、方法、阈值、评价定义和停止顺序。禁止访问仓外私有分数、真实尝试目录、测试数据或标签，禁止训练、推断、RGB 读取、安装、实验下载及网络探测。GitHub 协作照常。真实 fit、calibration、development、E3 全部 NOT_RUN，始终 `release_authorized=false`。

### 1. 固定版本和证据

先读 AGENTS.md、instructions/CURRENT_TASK.md、#62 原文、上轮补充、#63 报告及两次验收。核对原分支 `research/task-019-complementary-phases`、干净工作树和起点 `b494ca3730c9c03cd1f17771f4f9d67391411704`，保留 `0e4a5df → f2a89be → b494ca3`。按对应提交树复核旧 35 项、上轮 23 项及上轮配置 LF SHA-256 `02ba97083bf908a977d4349635eb9898853be69758b7c96cece928fd56b7ea69`。保留原协议、历史代码快照、所有回执及失败记录。新建本轮补充协议、版本化配置和独立结果目录，绑定实际执行代码、测试及评价入口，先提交再在干净提交上复验。旧回执关联原生产提交，不得更新旧摘要迁就新代码。

### 2. 官方库审计必须逐格重算

- 修复 `phase_revision.py` 与 `phase_revised_metrics.py`。用内存或临时合成副本复现旧问题：八格 revision 全 UNAVAILABLE、缺依赖、余盘不足、逐命令退出码 [0,0,0,1] 均保持，汇总改成成功并同步输出摘要。旧版误判必须留证，修订版须拒绝，说明具体矛盾。再分别注入一格失败、缺格/重复、版本不符、非有限、错误退出码、资源超限和缺少必需证据，避免仅凭某一项失败掩盖其他漏洞。
- 从八个唯一组合的输入和掩码摘要、逐格 revision 记录、实际版本、设备、dtype、官方 .30 有限性、.30/.05 独立积分误差、预测封印、逐件直方图与重抽结果、逐命令退出码和资源测量推导状态，再校对 metrics、validation、receipt。原始 original 路径单列。证据自洽的阻塞应可核实，证据矛盾须审计失败并非零退出。只有修订路径八格实跑全部通过且其他条件齐备才可报 E0_SYNTHETIC_PASS。技术通过仍不得放行真实阶段。

### 3. 逐件复算必须约束裁决和虚拟入口

- 修复 `phase_audit.py`、`phase_run.py` 及关联统计实现。固定反例为合成十类各一件正常件，C20/P 每件域数 2/1、报警像素 4/2，逐件汇总 20/10 应为 STOP_DEV_FRAGMENTATION。伪造汇总 10/10、PASS 并保持文件摘要和封印自洽。新版审计和虚拟 test 前序检查都必须拒绝，且在创建 test 目录、attempt、读取模拟目标前拒绝。另验自洽 STOP 能如实归档并阻止后继，自洽 PASS 可继续虚拟链路。
- 按类别、物件顺序、角色及配对重抽权重重算域数、正常像素率与报警件率差区间，逐项对照小表、risk、exit、seal。虚拟测试阶段同样交叉核对正常风险、ER/EHV/MB 三个比值及普通和校正区间、可复算护栏、分项及最终裁决。加入汇总与明细各自自洽但互相矛盾的测试。明确像素 AP/AUPRO 的重建边界，保留已通过的真实入口封堵和统计优先级测试。

### 4. 官方库合成复验与一次性交付

优先选已有可用 GPU、历史环境及足够空间的执行端。先核对 Python 3.11.11、PyTorch 2.2.2、ADEval 1.1.0、NumPy 1.26.4、SciPy 1.13.0、CUDA 实际构建和可用性、余盘 ≥30 GiB。沿用 E0+fit 4 小时、RSS 与加速设备 allocated 各 ≤8 GiB、仓外新增 ≤20 GiB 限制。仅用合成数据执行 16²/224² × ramp/strong × CPU/CUDA，原始与修订逐格并列。保留 50 箱、原精度约定和容差，贯通封印、evaluate_class、官方累计器、重抽、汇总与独立审计。不得用替代直方图、NaN 置零、改指标或删例取得通过。若官方非有限，保留原始输出与 BLOCKED_IMPLEMENTATION，单列诊断。若环境缺失，完成可运行整改，明确实跑数和阻塞原因，提供可在合规环境独立复跑的同版本命令，不将未运行计为通过。

重跑既有 24 项及新增回归，提交两个反例修复前后对照、正例、八格明细、退出码、资源测量与可复核摘要。同步原报告、结果索引、README、CURRENT_TASK、ACCEPTANCE_LOG、RESEARCH_DECISIONS、RESEARCH_PROGRESS 和 reports/README。将 CURRENT_TASK.md 中仍称 TASK-018 为当前任务、核心补充待复核的旧文改为历史结论。自检后推送原分支、更新原草稿 PR，回报精确 head、测试和证据链接，等待独立验收。**不另开任务或 PR，不强推、不合并、不启动 TASK-020。**
