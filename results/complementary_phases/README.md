# TASK-019 evidence

- [Registered protocol](../../instructions/TASK-019.md)
- [Execution report](../../reports/TASK-019-COMPLEMENTARY-PHASES-REPORT.md)
- [Mathematical derivation](MATH.md)
- [Frozen staged configuration](freeze.json)
- [Original cloud preflight receipt](preflight.json)

## Local E0 only

- [Registered E0 exit](e0.json) records a single PASS on the historical PyTorch readout and the synthetic histogram backend.
- [Local readiness receipt](e0-local.json) records 390 verified normal archives and a **BLOCKED_IMPLEMENTATION** result for the supplemental ADEval checks. The default CPU path failed on synthetic FP32 maps. The CUDA accumulator returned a nonfinite value on the ramp fixture.
- [Read-only supplemental audit](audit_e0.py) checks the allow-listed normal ZIP containers without decoding scores. The report documents the arguments. Exit 1 with the recorded JSON indicates a compatibility block. No real fit, calibration, development or test run is authorized.
- The following command replays the original cloud receipt and public aggregate checks only. Its historical resource status is retained.

Run the framework-free receipt auditor from the repository root:

```sh
python -B -m tools.attribution.phase_audit
```

No real fit or subsequent attempt receipt, phase seal, 120 real designs, calibration thresholds,
or real prediction/metric tables were generated. The prospective phase exit
and seal format in the implementation does not imply that a phase has passed.
The pinned history is prior work, not a result of C20.
