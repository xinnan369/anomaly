# TASK-018 证据索引

[报告](../../reports/TASK-018-CONTEXT-MATCHING-REPORT.md) · [预登记](../../instructions/TASK-018.md) · [配置及绑定](freeze.json) · [虚拟验证](e0.json) · [失败封存](fit-failure.json)

仓外隔离输出根的 fit 子目录只含 [attempt](failure/attempt.json)、[exit](failure/exit.json)、[模型和元数据](failure/fit-assets.csv)、[归档输入](failure/fit-inputs.csv)。此处四份副本按原字节保存。[Bird 公开登记](registered-bird.json)补列历史清单的期望值，未补造探针测量。没有成功的 fit 封印。

## 只读复核

从仓库根运行 `python -B results/context_matching/audit.py`。只依赖标准库，核对原始凭证、规范化换行后的代码与配置 SHA-256、历史弱响应计数和 R−J 点差。另有 `python -B -m tools.attribution.context_stats`，仅需 NumPy，支持已成功封印阶段的逐件和逐视角小表；本次无真实下游表。重建精确 AP、AUPRO、工作点、分组图与对应区间仍需完整像素、标签及重抽信息。

## 实际运行记录（去敏，禁止重放真实阶段）

PY 为既有 WSL 解释器，GIT 为工作树对应 Git。各大写根变量均为逻辑别名。CACHE 与 INVENTORY 对应 012B 及其 inventory2，HISTORY 为 013，TARGETS 为 008C3（未启用）。META、UPSTREAM、WEIGHTS、MAIN_RGB 对应 002，BIRD_RGB、OTHER_RGB 对应 004。OUTPUT 为 E 盘独立 task-018。GitHub 只用于任务及交付。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
"$PY" -B -m tools.attribution.context_matching freeze --git "$GIT"
TASK018_CUDA=1 "$PY" -B -m unittest discover -s tests/attribution -p test_context_matching.py -v
"$PY" -B -u -m tools.attribution.context_matching fit --git "$GIT" --source-git git --device cuda:0 \
  --output "$OUTPUT" --cache "$CACHE" --inventory "$INVENTORY" --meta "$META" \
  --upstream "$UPSTREAM" --weights "$WEIGHTS" --history "$HISTORY" --targets "$TARGETS" \
  --main_rgb "$MAIN_RGB" --bird_rgb "$BIRD_RGB" --other_rgb "$OTHER_RGB"
```
