# TASK-021 V2 · 单件布局恢复复验

Historical failed run; immutable experimental outcome. See [prospective V3 result](TASK-021-RECOVERY-V3.md) for the later, separately authorized recovery.

[验收及整改授权](https://github.com/xinnan369/anomaly/pull/69#pullrequestreview-6452573274) · [V2 冻结协议](../instructions/TASK-021-RECOVERY.md) · [V2 证据索引](../results/inference_efficiency_v2/README.md) · [V1 历史报告](TASK-021-INFERENCE-EFFICIENCY.md)

**BLOCKED_NUMERIC_FIT / DEVELOPMENT GATE NOT_RUN / BENCH NOT_RUN。** V2 在正常 fit 的第一项逐灯匹配检查停止。没有验证 V2 的开发集数值表现；没有任何正式时延、30% 工程判断、成本或摊销结果。P 保留，原 PR #69 继续作为草稿等待复验。

## 1. 按验收意见完成的实现和合成验证

1. V2 不用 B40 切片替代正式子库：同一方法的编码、FP16 落盘、读回与有序键／形状／gamma／字节／摘要在 gate 和 bench 共用。设定 B/P 共库。独立审计要求 gate 与 bench 的实际库绑定相同。
2. 用五法同一固定规则打包单件已有输入，每批 20，预期 6/12/12/12/24 批。实测轨迹在编码、匹配、库访问分别获取，独立审计比对；同形状错灯、错相位和替换库均有失败测试。匹配的矩阵零占位不编码额外图，也不是第二件实物，输出不参与决策，若有正式计时会计入其开销。
3. 成本和图表转换接实际原始小表的结构；共享 B/P、C20 gamma 已包含和其他未知成本分别记录，实测分段不用比例拆估。本机历史 WSL 环境全部 **35 项合成测试通过**，含 1,475 行合成链路到独立审计、成本和三幅 SVG；这些图不是研究结果。

## 2. 实际 fit 首错与隔离诊断

本机 RTX 3090 / Ubuntu 22.04 WSL / Python 3.11.11 / Torch 2.2.2+cu121。在 Bird 正常 fit 首视角，只生成 B40 四相位 18 件参考库（编码 720 输入、36 满批；四个 FP16 NPY 共 1,097,349,632 字节，私有）。首相位 O 的固定 V2 匹配布局与历史 18 行留一匹配对照的逐灯差 **3.0994415×10⁻⁶ > 2×10⁻⁶**，退出 1；其余方法的真实 fit 探针未执行，也未进入 50 项正常开发验证。实际结束 2026-12-22 03:41:54 UTC。

| 同一 Bird fit 首视角 | 完整 FP16 库与历史摘要 | 历史 18 行留一 vs 封存逐灯 | V2 零占位 vs 18 行留一逐灯最大差 |
| --- | --- | ---: | ---: |
| O | 相同 | 0 | 3.0994415e−6 |
| H | 相同 | 0 | 3.5762787e−6 |
| V | 相同 | 0 | 3.5762787e−6 |
| D | 相同 | 0 | 3.6954880e−6 |

后三相位来自首错之后的只读隔离诊断，不是原探针通过项。诊断仅用这次已经写出的 fit 库及历史正常 fit 封存分数，没有重新编码 RGB。保留其余参考槽位、只换掉自身的控制也给出相同逐灯差；把历史批形状恢复为 18 行留一后与归档逐位一致。结论限于该视角：在库特征完全相同的情况下，数值差仍出现在匹配阶段。这里的 18 行历史 fit 对照不同于 V1 失败时的双件开发对照；不能据此断言 V2 会或不会通过开发集，也不确证具体 CUDA 内核根因。逐灯门槛独立于融合后原生格、63² 和 224² 门槛，不能用后者替代。

## 3. 执行链与交付边界

V1 归档 `ebe2eaf64f43262df655db4d566d76a8738b8fe1` → V2 冻结 `33fafc08901bab8d089345ab72aef7233c11a2bd` → 本次阻塞归档。原协议、首错、回执及实现不变。实际命令（私有根脱敏）：

```sh
"$PY" -B -m unittest discover -v -s tests/attribution -p 'test_efficiency*.py'
"$PY" -B -m tools.attribution.efficiency_v2_run probe --repo "$REPO" --out "$FIT_OUT" --commit "$V2_FREEZE" --rgb "$RGB" --upstream-inputs "$INPUTS"
"$PY" -B -m tools.attribution.efficiency_v2_fit_diagnostic "$REPO" "$RGB" "$INPUTS" "$FIT_OUT"
```

正式逐件计时仍 **0 / 1,475**。未读取开发图像或分数，也未访问校准／测试样本、没有安装／下载、没有调整容差，没有重开旧试验或启用其他实现。真实部署主统计量、区间、门槛、摊销与论文图均不可判定；不存在可用的真实 SVG。维护原草稿，不合并，不启动 TASK-022。
