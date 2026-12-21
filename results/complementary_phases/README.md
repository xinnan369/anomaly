# TASK-019 evidence

**2026-12-21 · [TASK-019 E3 单次评价](../../reports/TASK-019-COMPLEMENTARY-PHASES-REPORT.md)**　GO_PHASE_EFFICIENCY_EXPLORATORY。C20 宏 Pixel AP 15.92735%，同预算相对 B +0.32948 个百分点，8/10 类提高。仅已见数据探索，保留 P，等待独立验收。

## E3 v1 · 已见十类

- [冻结](e3-v1/freeze.json)、[预检](e3-v1/preflight.json)、[独占登记](e3-v1/reservation.json)、[输入](e3-v1/access.json)、[预测索引](e3-v1/prediction-index.json)、[读出校验](e3-v1/replay.json)、[回执](e3-v1/receipt.json)、[预测时间](e3-v1/costs.json)、[评分时间](e3-v1/score-time.json)。
- [判决与区间](e3-v1/summary.json)、[宏平均](e3-v1/macro.json)、[逐类点估计](e3-v1/points.csv)、[固定点](e3-v1/fixed.csv)、[分灯组](e3-v1/groups.csv)、[误差分层](e3-v1/mse.csv)。比例以 0–1 表示，summary 内 AP 与率差为百分点。fixed 表 B 是 t_B，其他表 B 固定点用 Bcal。B 原阈值没有单列正常域。未计算的节点或像素对照留空。
- 每类同名后缀。以 Bird 为例，含[封印](e3-v1/Bird-seal.json)、[核验](e3-v1/Bird-regression.json)、[逐件](e3-v1/Bird-objects.csv)、[逐视角](e3-v1/Bird-views.csv)、[误差](e3-v1/Bird-errors.csv)、[局部诊断](e3-v1/Bird-diagnostics.json)、[近邻](e3-v1/Bird-near.csv)、[灯组](e3-v1/Bird-lamps.csv)、[触发与统计](e3-v1/Bird-score.json)、[仓外摘要](e3-v1/Bird-private-hashes.json)。identity 为类内顺序号。diagnostics 中 B 使用原阈值。
- 使用 Python 3.11.11、NumPy 1.26.4、SciPy 1.13.0，LF 检出运行 `python -B -m tools.attribution.e3_public`。不调用设备或读取私有分数。各阶段旧授权记录保留，真实 E3 不可再次启动。

- [Registered protocol](../../instructions/TASK-019.md)
- [Execution report](../../reports/TASK-019-COMPLEMENTARY-PHASES-REPORT.md)
- [Mathematical derivation](MATH.md)
- [Frozen staged configuration](freeze.json)
- [Original cloud preflight receipt](preflight.json)

## TASK-019 normal-v1 · PASS through development

[Authorization](normal-v1/authorization.json) · [Production freeze](normal-v1/freeze.json) · [Protocol](../../instructions/TASK-019-NORMAL.md). E3 NOT_RUN. Earlier sections describe historical gates.

| Stage | Sealed evidence | Details |
|---|---|---|
| Synthetic | [bridge](normal-v1/bridge/seal.json) | [26 tests](normal-v1/bridge/tests.json), [CUDA calls and repeats](normal-v1/bridge/calls.json) |
| Fit | [fit](normal-v1/fit/seal.json) | [cuts](normal-v1/fit/slices.json), [replay](normal-v1/fit/replay.json), [inputs](normal-v1/fit/access.json), per-class JSON and error CSV beside seal |
| Calibration | [calibration](normal-v1/calibration/seal.json) | [thresholds](normal-v1/calibration/thresholds.json), [budgets](normal-v1/calibration/budgets.json), [inputs](normal-v1/calibration/access.json) |
| Development | [development](normal-v1/development/seal.json) | [risk](normal-v1/development/risk.json), [summary](normal-v1/development/summary.json), [objects](normal-v1/development/objects.json), [views](normal-v1/development/views.csv), [errors](normal-v1/development/errors.json), [weight hashes](normal-v1/development/weights.json), [inputs](normal-v1/development/access.json) |

CPU check from the repository with full Git history, LF files and Python 3.11.11 in the historical environment: `python -B -m tools.attribution.normal019 audit development`. See the report for the Python 3.13 summation caveat.

## E0 v5 stable scoring

[Protocol](../../instructions/TASK-019-E0-STABLE.md) · [First rejected capture](e0-stable-v5/initial/receipt.json) · [Source binding](e0-stable-v5/freeze-v5-source.json) · [Calls](e0-stable-v5/calls.json) · [Tests](e0-stable-v5/validation.json) · [Execution](e0-stable-v5/execution.json) · [Receipt](e0-stable-v5/receipt.json) · [Audit](e0-stable-v5/audit.json)

Run `python -B -m tools.attribution.stable_e0 audit` from the repository root with full history and NumPy. CUDA stable scoring and the separate CPU control passed synthetic checks. Each retained two official NaN cells. No release or real-stage authorization.

## E0 interface v4

[Protocol](../../instructions/TASK-019-E0-INTERFACE.md) · [Freeze](e0-interface-v4/freeze-v4.json) · [Matrix](e0-interface-v4/metrics.json) · [Tests](e0-interface-v4/validation.json) · [Execution](e0-interface-v4/execution.json) · [Receipt](e0-interface-v4/receipt.json) · [Audit](e0-interface-v4/audit.json)

Run `python -B -m tools.attribution.phase_revision audit` from the repository root with full Git history and NumPy. Exit 0 confirms the blocked evidence. Original passed 2/8 and revision passed 4/8. All four strong cells reached paired resampling. All four ramp cells returned official NaN. Geometric agreement in 8/8 cells cannot authorize release. Use historical commits for the older verification commands below.

## Official ADEval rerun on 6b704cf

All eight paired cells ran. Original passed two and revision passed none. BLOCKED_IMPLEMENTATION. No release.

[Matrix](e0-official-v3/metrics.json) · [Checks](e0-official-v3/validation.json) · [Receipt](e0-official-v3/receipt.json) · [Resources](e0-official-v3/execution.json) · [Recalculation](e0-official-v3/audit.json) · [Counterexamples](e0-official-v3/counterexamples.json)

Run [the verifier](e0-official-v3/verify.py) from the repository root with full Git history and NumPy.

```sh
python -B results/complementary_phases/e0-official-v3/verify.py
```

Exit 0 confirms the blocked record. The historical phase_audit command below targets the earlier archive. See the report for [counterexample replay](e0-official-v3/counterexamples.py) instructions.

## Second E0 audit revision

[Scope](../../instructions/TASK-019-E0-AUDIT.md) · [Inputs](e0-audit/freeze-v3.json) · [Receipt](e0-audit/receipt.json) · [Checks](e0-audit/validation.json) · [Matrix](e0-audit/metrics.json)

All 28 synthetic and engineering checks passed. No official accumulator cell ran. The audit verifies consistency of a blocked record. Its successful exit cannot authorize execution.

## First E0 revision

- [Revision protocol](../../instructions/TASK-019-E0-REVISION.md)
- [Frozen revision](e0-revision/freeze-v2.json) · [Receipt](e0-revision/receipt.json)
- [Synthetic tests](e0-revision/validation.json) · [Metric matrix](e0-revision/metrics.json)

All real entry points are locked. Prior receipts and findings are historical, not release authority.
The versioned audit recomputes captured provenance; paired synthetic tables are audited in the
stage fixture tests. Tests do not certify real AUPRO or authorize real work.

## Historical local E0 only

- [Registered E0 exit](e0.json) records a single PASS on the historical PyTorch readout and the synthetic histogram backend.
- [Local readiness receipt](e0-local.json) records 390 verified normal archives and a **BLOCKED_IMPLEMENTATION** result for the supplemental ADEval checks. The default CPU path failed on synthetic FP32 maps. The CUDA accumulator returned a nonfinite value on the ramp fixture.
- [Archived supplemental audit](https://github.com/xinnan369/anomaly/blob/0e4a5dfab64a002fe0b3b607e59506a643ba1092/results/complementary_phases/audit_e0.py) checked the allow-listed normal ZIP containers without decoding scores. The report documents the arguments. Exit 1 with the recorded JSON indicates a compatibility block. No real fit, calibration, development or test run is authorized.
- The following command distinguishes the original cloud receipt, local receipts and current revision.

Run the framework-free receipt auditor from the repository root:

```sh
python -B -m tools.attribution.phase_audit
```

No real fit or subsequent attempt receipt, phase seal, 120 real designs, calibration thresholds,
or real prediction/metric tables were generated. The prospective phase exit
and seal format in the implementation does not imply that a phase has passed.
The pinned history is prior work, not a result of C20.
