# TASK-021: frozen deployment-efficiency protocol

Authority: [Issue #68](https://github.com/xinnan369/anomaly/issues/68).
Parent: b8913c5bb90ddf9ed7316e0b21284f7ec98eebe9; new branch
`research/task-021-inference-efficiency`; stacked draft only. P stays frozen.
No calibration, test, training, threshold tuning, old experiment entry, new
downloads/installations, raw-data publication, or TASK-022.

## Algorithm and assets

Bind source/weights and normal ordered identities to verified TASK-013/014/019
Git blobs and asset digests through `efficiency_assets.py`. Roles are fit (180,
18/category) and development (59, 5 Dice / 6 each other); 12 views × 10 RGB read
per item. Geometry: 448, reflect half patch shift, DINOv2 ViT-B/14 reg4 block 8,
FP32 norm then FP16 valid tokens, FP32 re-normalization, frozen per-view phase
gamma, 18 references of the same category/view/lamp/phase, valid 5×5 candidates.
A=O ten lamps and native 32² readout. B=013 frozen 10 O plus 3/3/4 phases and
014 direct average; P uses the same exact forwards and B plus whole-object
stable score reassignment; C20 only the frozen OD/HV slices, five per phase;
B40 all phases with 014 accumulation. For B/C20/B40 use original 63²-to-224²
geometry. Precision and arithmetic order follow the historical pure kernels.
Common batch cap 20, seeds 420210/420211. Full reference and first-object
all-view independent archival correctness gate is separate from timing.
Block on a native/63² or native distance difference >2e−6 or 224² difference
>1e−5; P also verifies independent lexicographic order and score multiset.

## Timing and evidence

Model loaded and known category library built before request. Primary latency
from first RGB read to CPU-ready 12×224²; includes data integrity, decode,
resize, shift, reference loads and transfers, actual CUDA forward, matching,
fusion, readout and sorting. Sync at boundaries; no added diagnostic stage
syncs in primary. Private paths and image identities never exported.
Method-specific FP16 per view/phase serialized library streaming, OS page
cache uncontrolled, not a cold-start study. Class sequential, a full prewarm per
class/method, first request reported, five balanced repeats per object with all
1,475 required, full stage split on each class's first object. Distinguish
on-request preprocessing/forward grouping and diagnostic instrumentation
overhead. P shares B setup. C20 design is an independently measured full fit
four-phase leave-one pass, separate from deploy bank; existing frozen gamma
cost is identified, not imputed as zero. Leave-one fit removes self;
no fit timing row enters development. Class blocks can be resumed only at
sealed class boundaries and on identical commit and gate receipt. Do not
overwrite failed evidence, remove worst runs, or change limits on failure.

Statistics: five-repeat median per object; class means, then ten classes
equal weight. S=100×(1−T_C20/T_B40), 10,000 classwise paired object bootstrap
resamples retaining all five methods and repeats, linear percentile interval.
Engineering point target S≥30%; interval-bound target and stable S>0 evidence
separate. Includes class and leave-one-class variation. Amortize at
1/10/100/1000 and report only supported crossover. Historical AP is from a
separate seen cohort, and is not re-estimated. Mark absent/inconclusive
measurements, never substitute FLOPs or synthetic figures for real timings.

The chronological local commands use the existing WSL CUDA Python 3.11 with
`python -B -m tools.attribution.efficiency_run`: `probe` with initial commit
and isolated output; commit its sanitized receipt to
`results/inference_efficiency/fit-probe.json` once checked; run `gate` with
the resulting clean commit; `bench --gate <gate.json>` only with all 50 gate
checks passed at that same commit. Normal roles and no external state may be
enabled by CLI flags. The asset root arguments must be existing private bindings.
The exact command with redacted roots and outcomes is archived separately.
