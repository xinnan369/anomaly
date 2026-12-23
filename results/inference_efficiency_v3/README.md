# TASK-021 V3 evidence

[Report](../../reports/TASK-021-RECOVERY-V3.md) | [Frozen protocol](../../instructions/TASK-021-RECOVERY-V3.md). V1/V2 archives remain unchanged.

- [Fit probe](fit-probe.json), [64 checks](fit-checks.jsonl)
- [Development gate](gate/gate.json), [execution and digests](gate/execution.json), 50 per-method/class gate receipts
- [Observed timings](bench/latency.csv), [statistics](bench/timings.json), [execution and digests](bench/execution.json), 10 class seals; trace budget, bank bindings, excluded warmups, costs and diagnostics
- [Independent audit](publication/independent-audit.json) PASS, [publication hashes](publication/publication-receipt.json)
- [Historical AP only](publication/historical-ap.json), [from-scratch amortization](publication/amortization.json), [frozen-configuration conditional amortization](publication/amortization-frozen-configuration.json)
- [Accuracy vs latency](publication/figure-1-accuracy-latency.svg), [stage diagnostics](publication/figure-2-stage-diagnostics.svg), [bank and amortized cost](publication/figure-3-bank-and-amortized.svg)

1,475/1,475 normal-dev records, 42.783924% C20 vs B40 saving (paired 95% CI 42.290331–43.304867%), ENGINEERING_POINT_TARGET_MET; P remains frozen. No raw or test assets. Pending independent acceptance.
