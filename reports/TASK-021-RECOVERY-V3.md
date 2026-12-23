# TASK-021 V3 — End-to-end localization efficiency

[Authorized V3 review](https://github.com/xinnan369/anomaly/pull/69#pullrequestreview-6453102343) · [Frozen protocol](../instructions/TASK-021-RECOVERY-V3.md) · [Evidence](../results/inference_efficiency_v3/README.md) · [Original PR #69](https://github.com/xinnan369/anomaly/pull/69)

**ENGINEERING_POINT_TARGET_MET; independent trace audit PASS.** This is a hardware- and protocol-specific engineering result, not a new defect-localization evaluation or acceptance/merge. Retain P.

## Gates and chronology

V1 failed the first real development parity check (Bird/A native maximum 5.19e-6 > 2e-6); V2 failed the fit cross-layout check (3.10e-6 > 2e-6). Both formal timing runs were NOT_RUN; their original evidence is unchanged. The second review prospectively authorized the V3 same-layout fit witness only. Code freeze `decb626c42839eba4a2d74f1d1fe5ca6f894bdf7`; production commit `33dfb4c4e72db275ff6048db2371eafc657d637c`. All 38 synthetic tests passed. The normal fit probe passed 64/64 checks, with zero maximum error against the historical 18-row FP16 archive and the independent two-row deployment witness. Cross-layout discrepancies remain recorded diagnostics, not retrospectively passed V2 criteria. The original development gate passed 50/50 checks (all twelve views of the first normal development item, five methods, ten classes); lamp, native and 224 map maxima were all zero; P historical pixel changes zero. No tolerance widened. Gate/benchmark bank identity verified.

Formal timing began 2026-12-22 08:35:07 UTC and exited successfully 2026-12-23 04:40:02 UTC (~20 h 05 min elapsed, including untimed per-class setup and diagnostics). All ten class receipts sealed, 59 normal development specimens, five randomized paired repeats per method, 1,475 timed full-item records, 17,700 view operations, 177,000 image reads and 389,400 encodes. No calibration/test images, new training, historical E3 rerun, or P change.

## Measured deployment

RTX 3090, WSL, Python 3.11.11, Torch 2.2.2+cu121, CUDA 12.1; batch 20, four CPU threads. End-to-end wall clock `perf_counter_ns`, CUDA synchronized boundaries, host output; raw RGB read, preprocessing, transfer, encoding, method-specific FP16 reference read and matching, fusion (and P sorting). No cached embeddings in timed queries. Excluded warmups and stage diagnostics are separately archived; page cache uncontrolled, no claim of independent hardware replay or speed on another device. Peak recorded host RSS 4,189,769,728 B; CUDA allocated 3,901,009,920 B, reserved 5,146,411,008 B. Model startup/binding 12.34 s, excluded shared startup.

| Method | Macro mean s/item | Median s/item | P95 s/item | Historical seen-test pixel AP (%) |
| --- | ---: | ---: | ---: | ---: |
| A | 19.601 | 19.399 | 21.267 | 13.57390 |
| B | 33.496 | 32.829 | 35.869 | 15.59786 |
| P | 33.746 | 33.107 | 36.904 | 15.76569 |
| C20 | 33.249 | 32.727 | 35.112 | 15.92735 |
| B40 | 58.111 | 56.620 | 63.781 | 15.92695 |

Primary macro class-balanced mean of per-item five-repeat medians. C20/B40 saving **42.783924%** (speedup **1.747761x**); paired within-class specimen bootstrap, 10,000 draws seed 420211, 95% interval **[42.290331%, 43.304867%]**. Both point target >=30% and lower confidence endpoint >30% met; all ten classes faster (41.17–44.56% savings; leave-one-class-out 42.58–42.96%). Independent auditor reconstructed schedule, budget, 50 bank identities and bootstrap from the observed records; its CI agrees to rounding. It verifies trace consistency, not physical hardware activity or independent asset replay.

Accuracy points are from the pinned TASK-019 historical seen-test evidence only. The current normal-dev timing does not validate new defect AP, establish C20 superiority to R20, or authorize replacing P. TASK-020's paired sampling attribution and risk conclusions stand.

## Cost and diagnostics

Separate synchronized diagnostics (not additive primary wall-clock measurements) mean C20/B40 reference stage 21.378/42.116 s, encoding 3.096/6.064 s, matching 3.151/4.045 s. The recorded per-class reference bank payloads A/B(P shared)/C20/B40 are 3,397,387,776 / 6,647,470,080 / 6,584,100,864 / 13,168,195,584 B; C20 roughly half B40. Mean measured bank builds 318.444 / 230.445 / 230.994 / 348.240 s respectively; C20 additional design fit including gamma mean 249.074 s. These costs refer to actual method-specific bank construction, not retained simultaneously in GPU memory. B/P bank is shared once; C20 design includes gamma and cannot be double charged. From-scratch setup gamma for A/B/P/B40 is unknown, so no invented full break-even. Conditional frozen-configuration-only scenario excludes already supplied gamma/design and C20 durable strict saving starts at one item in all ten classes; this is not full from-scratch amortization. See [cost tables](../results/inference_efficiency_v3/publication/amortization.json), [conditional costs](../results/inference_efficiency_v3/publication/amortization-frozen-configuration.json), [stage diagnostics](../results/inference_efficiency_v3/publication/split-stage-seconds.json), and the three SVGs in the evidence index.

## Reproducibility and disposition

The independent audit PASS covers 1,475 schedule rows, 50 deployment bank bindings and paired statistics. Bench and gate execution output hashes and adapter publication receipt output hashes were verified before archive. No raw images, labels, embeddings, reference-bank arrays or private paths included. [Independent receipt](../results/inference_efficiency_v3/publication/independent-audit.json), [gate](../results/inference_efficiency_v3/gate/gate.json), [timing](../results/inference_efficiency_v3/bench/timings.json), [observed rows](../results/inference_efficiency_v3/bench/latency.csv). Run the existing `python -B -m tools.attribution.efficiency_v2_publish RAW_BENCH NEW_PUBLICATION --repo REPO` in the historical environment for audit and figures; this is analysis of sealed tabular records, not a new real run. Preserve historical V1/V2 failures. Original PR #69 remains draft and unmerged, pending external acceptance. #70/#71 are separately owner-authorized tasks, not launched by this result.
