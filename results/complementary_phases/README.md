# TASK-019 evidence

- [Registered protocol](../../instructions/TASK-019.md)
- [Execution report](../../reports/TASK-019-COMPLEMENTARY-PHASES-REPORT.md)
- [Mathematical derivation](MATH.md)
- [Frozen staged configuration](freeze.json)
- [Original cloud preflight receipt](preflight.json)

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
