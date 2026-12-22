# TASK-021 · V2 recovery protocol

Authority: [#69 independent review](https://github.com/xinnan369/anomaly/pull/69#pullrequestreview-6452573274)
under [Issue #68](https://github.com/xinnan369/anomaly/issues/68). Start from V1
archive `ebe2eaf64f43262df655db4d566d76a8738b8fe1` on the same branch and PR.
V1 initial failure and all previous artifacts remain unchanged. No calibration,
test, installation, experimental download, external trace transfer, training,
historical-stage repeat, merge, promotion, or TASK-022.

## Single frozen implementation

- Decode exactly the 120 authorized normal RGB source files from one specimen
  per timed request. Build one fixed packed queue in view, phase, frozen lamp
  order; each selected input is tagged at decoding/preprocessing. Apply its
  own retained half-patch shift before packing. Full 20-row encoder calls,
  exactly 6/12/12/12/24 for A/B/P/C20/B40. Recover by actual keys, remove the
  invalid trailing row/column by phase, and never reuse query intermediates
  across measured requests. Match and fuse only selected keys.
- Reference build per view packs phase, ordered fit specimen, lamp; pack sizes
  180/360/360/360/720 are divisible by 20. Path and bank contents are shared
  by B/P only. Native selected banks are serialized FP16 and read back through
  the same method-specific NPY access path in gate and benchmark. Bind actual
  ordered keys, shape, byte count, gamma and file digest before requests;
  compare rebuilt benchmark bindings against independently sealed gate
  bindings. The per-request ledger records observed encoder rows and shapes,
  both matcher and bank keys, actual bytes and verified library digests.
- Match each validated query group in frozen FP32 using its own library. Fix
  the historical two-row matrix layout by adding a **zero sentinel GEMM row**,
  never by forwarding or including another specimen. For a partial final
  two-lamp kernel block, append one zero lane and discard it. Padded results
  never contribute to any statistic or real-lamp output. The scheduled wall
  time includes padding and all transfers. Historical paired execution is
  an archival control, not a timed substitute; no time division. No change
  to model, precision, gamma, query budgets, roles, methods or criteria.
- Stage diagnostic separately actually measures RGB I/O/decode,
  resize/phase-shift/normalization preprocessing, transfer to device, model
  forward, reference read and transfer, matching, fusion/readout and optional
  P sort with boundary synchronization; it is not the primary latency.

## Sequence and evidence

1. Freeze this candidate and synthetic test pipeline. Probe using authorized
   Bird first fit view only, comparing native selected banks against projected
   full bank and leave-one matching, recording gamma/design parity, measured
   device/host peaks and serialized bytes. Do not use development performance
   to select an implementation. Existing local historical CUDA interpreter.
2. Commit sanitized successful fit receipt before entering a new normal gate.
   On each class's first development item across all 12 views, compare
   method-specific actual deploy bank outputs against independently sealed 013
   A/B/lamps, 014 B40, and 019 C20 archival projections. Requirements are
   original native-grid and per-lamp 2e-6, 63² 2e-6 on methods with that grid,
   224² 1e-5, plus the original P stability/multiset/area checks. Stop and
   archive the first discrepant class/method; no tuning or retries on dev.
3. Only if all 50 gates pass at an identical frozen revision, run the
   unchanged, balanced 59 x 5 x 5 timing protocol and original statistics,
   including 10,000 within-class paired-specimen bootstrap resamples.
   Record isolated bank build, shared B/P, standalone C20 design and unknown
   setup terms, warm first request, diagnostics, measurement interference
   limitations and audited actual input counts. Resume only at sealed class
   boundary on frozen hashes; do not pick runs. A null is never a zero.
4. Separate blocked states from scientific conclusions, sync docs, publish to
   original draft #69 and await review. No P change or follow-up task.

The executable is `python -B -m tools.attribution.efficiency_v2_run`
(`probe`, `gate`, then `bench --gate <gate directory>`), always with
`--repo --out --commit --rgb --upstream-inputs`. Use fresh physical output
directories for each stage; only the approved small evidence may be archived.
