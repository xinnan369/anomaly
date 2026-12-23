# TASK-021 · 冻结多光照定位与真实计算效率

Historical failed run; immutable experimental outcome. See [prospective V3 result](TASK-021-RECOVERY-V3.md) for the later, separately authorized recovery.

**V2 更新：** [另见恢复复验报告](TASK-021-RECOVERY-V2.md)。本页以下保留 V1 首轮记录；V2 未进入开发核验或正式计时。

[授权 #68](https://github.com/xinnan369/anomaly/issues/68) · [冻结协议](../instructions/TASK-021.md) · [证据索引](../results/inference_efficiency/README.md)

**BLOCKED_NUMERIC / BENCH NOT_RUN。** 本机 RTX 3090 能执行被冻结的编码、匹配和配对过程，但 Bird 正常开发首件的 A 路径未通过历史数值一致性门槛。**没有形成 C20 相对 B40 的时延或摊销结论。** P 保留，C20 不晋级，不启动 TASK-022。

## 1. 实际完成

- 直接在本机 Windows/WSL2 Ubuntu 22.04 运行，没有 Work/Codex 子任务、实验资源安装、下载、训练、旧阶段重跑或 calibration/test 数据访问。实际 Python 3.11.11、Torch 2.2.2+cu121、torchvision 0.17.2+cu121、NumPy 1.26.4；CUDA 12.1、RTX 3090、CPU 线程 4、编码批上限 20。
- 白名单由冻结父提交、正常清单和尺寸/摘要绑定，包含 180 个 fit、59 个 development、每件 120 张原始图。十类冻结相位/灯位与 gamma 绑定已核对。21 项合成测试通过；独立审计器的 1,475 行合成样例、防缺行/篡改检查、非恒定合成数据复算与 NPY 字节校验均通过。合成数据不产生实际时延值。
- Bird fit 首视角真实处理 720 张编码输入、36 个批调用；读图/解码及参考编码 31.5883 秒，四相位 gamma、留一正常匹配及配对设计另 1.7069 秒。该组 gamma 完全等同冻结值，C20 切片相同。此为单视角工程探针，不是完整建库或逐件定位时延。峰值宿主 RSS 2.60 GiB，CUDA allocated 3.10 GiB、reserved 3.85 GiB。B40 全类别 FP16 原始特征载荷按形状推算为 131,681,894,400 字节，非测量的部署库占用。

## 2. 首个独立数值门槛

| 对照 | 最大绝对差 | 冻结上限 | 状态 |
| --- | ---: | ---: | --- |
| Bird 首件 A 逐灯匹配分数 | 4.2915344e-5 | 2e-6 | 不通过 |
| 同件 A 原生 32² 分数图 | 5.1856041e-6 | 2e-6 | 不通过 |
| 同件 A 224² 读出 | 5.1856041e-6 | 1e-5 | 通过 |

检查使用真实正常开发首件的 12 个视角，并对照实物同源的历史正常分数档。第二项是 A 原生格上的容差，不能用 224² 的阈值替代。首个失败后退出 1；无全量通过回执、未进入 B/P/C20/B40 数值门槛、未启动正式计时。门槛中观察到的 31.1061 秒包含前置检查设定下的调用，**不是**主计时表中的样本；该验证用 B40 全参考库再选子集，不等同 A 的部署库读取。验证于 02:23:17 UTC 开始，02:32:27 UTC 结束，建对照库亦计入这一阶段墙钟时间。

### 单视角原因隔离

另在同一 Bird 首件、首视角做了一次非计时诊断。参考库 FP16 摘要与历史匹配，gamma 差为 0。重新采用历史双件编码和双件匹配时，逐灯及原生图均**逐位一致**；只改单件匹配，逐灯最大差 2.3842e−6；只改单件编码，逐灯差 2.5392e−5。单件编码与历史双件编码的首件有 344,154 个 FP16 特征元素不同，最大差 0.00048828125。结果指向历史批形状与单件部署计算的数值差异，编码是该视角的主要差异来源，匹配形状也有影响。这不证明其他类别或方法已通过，也不解释底层 CUDA 内核选择。双件仅用于隔离原因；不能当正式单件计时，也不能靠混入另一件来通过门槛。[原始小表](../results/inference_efficiency/batch-diagnostic.json)。

## 3. 执行链与复核

| 阶段 | 提交 |
| --- | --- |
| TASK-020 接受基点 | `b8913c5bb90ddf9ed7316e0b21284f7ec98eebe9` |
| 实现及协议冻结 | `d17c227ed4906ed13e927ed18b01926e2ec8a64e` |
| 加独立公开审计后开始 fit | `519125b609173d0c69bca34a6669b955cb619e3d` |
| 实测探针回执及 gate 冻结 | `f6538eb7f857d380d6590a7450ee58c5c7c1ca16` |

执行命令（私有根及解释器绝对路径已抽象；用上表阶段提交）：

```sh
"$PY" -B -m unittest discover -v -s tests/attribution -p 'test_efficiency_*.py'
"$PY" -B -m tools.attribution.efficiency_audit --self-test
"$PY" -B -m tools.attribution.efficiency_run probe --repo "$REPO" --out "$FIT_OUT" --commit "$FIT_SHA" --rgb "$RGB" --upstream-inputs "$INPUTS"
"$PY" -B -m tools.attribution.efficiency_run gate --repo "$REPO" --out "$GATE_OUT" --commit "$GATE_SHA" --rgb "$RGB" --upstream-inputs "$INPUTS"
"$PY" -B -m tools.attribution.efficiency_parity_diagnostic "$REPO" "$RGB" "$INPUTS" "$DIAGNOSTIC_OUT"
```

两个首次命令在数值实验开始前因 Windows/WSL 对换行与工作树状态识别不一致退出，根因修正仅限隔离 checkout 的 Git 配置；另一解释器缺少历史模型导入所需的 timm 子模块，未安装软件，改用 TASK-013 已登记的现有解释器。以上启动失败均未读真实 RGB。唯一完成的 fit 探针及唯一进入正常数值门槛的执行见证据索引。回执分别保留，不覆盖失败。

## 4. 未测项和可写结论

正式逐件逐轮数据 **0 / 1,475 行**。总体和逐类时延、C20/B40 节时率及 30% 工程判定、bootstrap 区间、真实部署库摊销和收支平衡点均未测或不可判定。没有任何合法的本轮 AP–时延、时延分解或建库摊销图；仅交付可生成三图的程序和合成校验。历史已见集 C20/B40 的宏 Pixel AP 15.92735% / 15.92695% 不变，不把它或编码预算用于推断在线提速。待独立验收；不调宽容差，不挑最快轮次，无新科学比较。
