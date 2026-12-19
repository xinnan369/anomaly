# TASK-016 结果索引

[协议](../../instructions/TASK-016.md) · [执行报告](../../reports/TASK-016-PAIRED-LOCAL-CONTRAST-REPORT.md) · [Issue #56](https://github.com/xinnan369/anomaly/issues/56)

- `freeze.json` 绑定当前协议、父版、脚本、统计和开发门槛。两份旧 freeze 与 `probe1-failure.json`、`fit1-failure.json` 追踪两次测试前启动故障；已封印阶段未重跑。
- `*-seal.json` 含版本、阶段状态、资源和输出哈希。`*-replay.csv` 有逐类逐视角历史分数回归。`*-inputs.csv` 有绑定及逐文件 SHA。`*-cost.csv` 报分阶段测量。
- `{calibration,development,test}-{area,views}-<类>.csv` 分别保存逐件和逐视角工作点计数与位置变化；包含历史 P 视角预算、缺口计数、覆盖和及分母。无像素分数、完整预测、掩膜或可读原身份。
- `*-effects-{macro,类}.csv` 为点值、差和区间（小数）。adjusted_low/high 为 [1/120,119/120]，low/high 为 95%。`test-decision.csv` 保存按协议判据，`test-leave-class.csv` 为十类各自留一。
- `test-near.csv` 必须先按 target（0.50/0.75/0.90）和 radius（7/14）各自筛选，再等权平均十类 FPR 和合计 FP，禁止混合工作点。`test-fixed-P50.csv` 使用 P 事后切点给两方法，`test-operating.csv` 为预算工作点。
- `test-mechanism.csv` 与 `test-paired-mechanism.csv` 给出分带/响应灯群的像素基数、增删、奖励、同灯减置换、相位差和符号。`test-AP-loss.csv` 为 A/B/C/D 损失分解，`test-AP-identity.csv` 核验共享分数多重集的 AP 恒等式。
- 大阵列、完整重抽仅留授权实验机的阶段目录，封印提供验证 SHA；未上传。

实际只读复算（工作树根，原有 WSL Python；无需访问真实测试数组）：

```bash
PY=/home/xinnan/.local/venvs/vicad-task-002-stage2/bin/python
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
"$PY" -B -m unittest discover -s tests/attribution -p test_paired_local.py
"$PY" -B -m tools.attribution.paired_local_verify development
"$PY" -B -m tools.attribution.paired_local_verify test
```

唯一 E3 的历史命令是 `bash tools/attribution/paired_local_run.sh test`，测试前修复后使用同一脚本的 `resume-fit`。命令仅记录来源，不作为再次运行授权。
