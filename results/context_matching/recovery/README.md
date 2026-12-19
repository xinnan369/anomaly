# TASK-018 恢复证据

[补充协议](../../../instructions/TASK-018-RECOVERY.md) · [报告](../../../reports/TASK-018-CONTEXT-MATCHING-REPORT.md) · [配置](freeze.json) · [原 PR #61](https://github.com/xinnan369/anomaly/pull/61)

|阶段|提交|证据|
|---|---|---|
|首次阻塞结档|9925e11da2ca3483d87b05a816944d327e669444|[首次封存](../fit-failure.json)|
|恢复预检|75177779acbac54a3768ce72421b18d1f1b93127|[对角屏蔽](virtual-diagonal.csv) · [同批](virtual-regression.csv) · [跨批](virtual-batch.csv) · [虚拟日志](virtual-events.jsonl)|
|fit PASS|210f2e974f810a193b4919f55fcbab427c3af3ee|[封印](fit-seal.json) · [退出](fit-exit.json) · [探针](fit-probe.csv) · [计时](fit-timing.csv)|
|校准 PASS|98cb6b159be4b11aa8ad8cb9509315f190a2f6bc|[封印](calibration-seal.json) · [退出](calibration-exit.json)|
|开发 STOP_DEV_FRAGMENTATION|49e798e864006af5e2649a3cdaaae877f4503f59|[封印](development-seal.json) · [退出](development-exit.json) · [宏区间](development-effects-macro.csv)|
|E3 NOT_RUN|无|未开启|

每个阶段的 outputs 为 LF 规范化哈希，external 为仓外原字节哈希。按阶段前缀查看 inputs、assets、objects、bank、regression、error、support、cost 和 replay。校准和开发的 area、views 按类分表，含冻结阈值与分母。仓外每阶段 events.jsonl 保存输入摘要、坐标和 FP64 抽查。[探针摘录](bird-probe-events.jsonl)取自 fit 首个 view 事件之前。原始资产与开发重抽数组未上传。

## 独立复算

从仓库根运行以下命令。第一条只需标准库，第二条另需 NumPy。原目录的审核预期输出首次阻塞，恢复审核预期输出开发阶段停止。小表可复算固定点统计、开发区间、回归及计时汇总，无法重建完整点积或私有图像。

```bash
python -B results/context_matching/audit.py
python -B -m tools.attribution.audit018
```

## 已执行命令（仅存档）

沿用[首次环境与只读参数](../README.md)，ARGS 为同序参数数组，输出根改为 E 盘独立 task-018-recovery。下列各阶段之间分别检查远端父线、提交及封印，无重放许可。

```bash
TASK018_CUDA=1 "$PY" -B -m unittest discover -s tests/attribution -p test_context_matching.py -v
R018_TABLES=results/context_matching/recovery "$PY" -B -m unittest discover -s tests/attribution -p test_recover018.py -v
"$PY" -B -m tools.attribution.recover018 freeze --git "$GIT"
"$PY" -B -u -m tools.attribution.recover018 fit "${ARGS[@]}"
"$PY" -B -u -m tools.attribution.recover018 calibration "${ARGS[@]}"
"$PY" -B -u -m tools.attribution.recover018 development "${ARGS[@]}"
```
