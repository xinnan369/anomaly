# TASK-024B: independent reanalysis of the TASK-021 V3 timing ledger

**Outcome: engineering target met on the measured system.** In the same 59 normal development objects, C20 took 33.249 s per twelve-view object, against 58.111 s for B40. This is **42.783924% less wall time** (1.747761× speedup), paired 95% interval **[42.290331%, 43.304867%]**. Both the point and lower interval bound clear 30%. No historical timing, feature extraction, prediction or score was rerun. P is retained. These estimates are not timings for ViT-S, Eyecandies, arbitrary GPUs, other I/O configurations, or defect localization accuracy.

## What was measured

| Method | Effective encodes/view | Mean s/object | Median s/object | P95 s/object |
|:--|--:|--:|--:|--:|
| A | 10 | 19.601 | 19.399 | 21.267 |
| B | 20 | 33.496 | 32.829 | 35.869 |
| P | 20 | 33.746 | 33.107 | 36.904 |
| C20 | 20 | 33.249 | 32.727 | 35.112 |
| B40 | 40 | 58.111 | 56.620 | 63.781 |

The primary unit is one normal development object, not an image, forward pass, defect, or repeat. All methods read the same twelve views × ten original RGB images per request. A uses the unshifted inputs; B uses the frozen 10/3/3/4 assignment and P reassigns B scores over the whole object. C20 uses complementary five-light groups per phase; B40 uses all ten in all four phases. Thus C20 halves **logical encodes** relative to B40, not the number of raw RGB reads or the end-to-end time. The frozen ViT-B/14-reg4 block-8 path uses 448-pixel inputs, FP32 normalization then FP16 valid reference tokens, FP32 renormalization, per-view/phase gamma and 18 normal same-class references. All calls have batch size 20; the complete view result is a 224 × 224 score map.

The original main clock ran from the first RGB read until **twelve CPU-ready maps**. Synchronized CUDA endpoints enclosed input integrity checks, decode, resize and shifted inputs, transfers, encoding, reference loads, neighborhood matching, fusion/readout and any P sorting. Offline reference construction/design, model binding/startup (12.338 s), prewarm, validation, scoring and separately instrumented stage probes are excluded. No cached query embeddings; OS page cache was uncontrolled. WSL, RTX 3090, Python 3.11.11, torch 2.2.2+cu121, CUDA 12.1, four CPU threads. These are steady-state serial local measurements on normally functioning objects, **not cold-start, parallel throughput, or an independent hardware replay**.

## Independent calculation

The code independently parses the raw public [ledger](https://github.com/xinnan369/anomaly/blob/0b91d494c0e6650ba6dbfa3052956c8b243b1ac6/results/inference_efficiency_v3/bench/latency.csv), not the old summary or its software. It reads sibling files by immutable Git object without using the sibling worktree. Ten classes × six objects except Dice (five), five methods × five rotated-order trials each = 1,475 timed object records. All 25 method-position cells have 59 occurrences. The 708 distinct views generated 17,700 repeated timed view operations; the trace contains 177,000 original RGB reads and 389,400 encodes. Actual entrypoint traces confirm each batch shape and each method's ordered view/phase/lamp, match, reference digest and byte count. All ten class receipts, all 50 gate/deployment bank identities, B/P bank sharing, and the main execution artifact hashes were checked. This authenticates recorded traces, not the physical source images or device activity.

Take the five-repeat median for each (object, method). The primary mean is then the arithmetic mean within each class, followed by the equal-weight mean over ten classes. The overall median and P95 are the inverse empirical CDF with equal class mass; they are **not** averages of class quantiles or pooled raw repeat quantiles. Within-class median/P95 use linear quantiles of the item medians. The order RNG is PCG64 seed 420210; each object's initial order is rotated over five rounds. For the primary interval, PCG64 seed 420211 generates 10,000 within-class draws of complete, paired objects; the same indices select every method. The percentile interval uses linear interpolation. Saving = 100 × (1 − T_C20/T_B40); speedup = T_B40/T_C20. Classes are fixed, not resampled. Class savings ranged from 41.165452% (Tube) to 44.560017% (Holder); after deleting each class in turn, the macro range was 42.583129–42.959036%. [189 differences](original-vs-recomputed.csv) against sealed statistics are at most 2.14 × 10⁻¹⁴ in their own units. No conflict.

## Map parity and negative evidence

V1 stopped at the first real Bird/A development parity check (native max 5.19 × 10⁻⁶, above 2 × 10⁻⁶); V2 stopped at cross-layout matching on normal fit (3.10 × 10⁻⁶, also above 2 × 10⁻⁶). **Neither has formal timing.** The independently authorized V3 fit witness compares like with like in memory layout; earlier cross-layout discrepancies remain diagnostics, not a retrospective pass. V3 recorded 64/64 fit checks and 50/50 original development gates. The latter cover the first development specimen in each class and all five methods/twelve views, not all 59 specimens for map parity. Independent recomputation from the public receipts found max distance, native/63-grid and 224-pixel errors all zero, and zero changed pixels versus the historical P result. Original development tolerances 2 × 10⁻⁶ for distance/native and 1 × 10⁻⁵ at 224 remained fixed; no recalibration. No prediction maps were opened here. See the [prospective V3 protocol](https://github.com/xinnan369/anomaly/blob/0b91d494c0e6650ba6dbfa3052956c8b243b1ac6/instructions/TASK-021-RECOVERY-V3.md).

## Costs and limits

| Method | FP16 reference files, bytes/class | Mean bank build s/class | Extra design (s/class) |
|:--|--:|--:|:--|
| A | 3,397,387,776 | 318.444 | Not applicable; separate historical gamma cost NA |
| B, P (shared, count once) | 6,647,470,080 | 230.445 | Not applicable; separate historical gamma cost NA |
| C20 | 6,584,100,864 | 230.994 | 249.074 including gamma |
| B40 | 13,168,195,584 | 348.240 | Not applicable; separate historical gamma cost NA |

The reference bytes describe the serialized per-class banks, **not** GPU memory held concurrently. Main trace peaks 3,901,009,920 B CUDA allocated, 5,146,411,008 B reserved, 4,189,769,728 B host RSS (process high-water; method entries are not incremental allocations). Separate stage probes for C20/B40 averaged **21.378/42.116 s** in reference I/O, **3.096/6.064 s** encoding and **3.151/4.045 s** matching, so encoding cost alone does not account for the measured saving. These extra synchronized probes are not additive parts of the primary wall clock. Model startup is shared and excluded. Independent recomputation at 1, 10, 100, 1,000 objects/class checks original charges. Without historical gamma fitting costs for A/B/P/B40, a **from-scratch C20–B40 payback is NA**. When both methods are given the already-frozen designs/gammas and only their banks must be built, strict C20 savings start at one query in all ten classes. This conditional statement must not be presented as a new-system payback.

Historical TASK-019 seen-test Pixel AP is a separate accuracy axis, not re-estimated by the timing run. Side-by-side figures do not align individual test defects with normal development timing observations. No measured speed or ranking transfers to other backbones, Eyecandies, thresholds or runtimes.

## Files and reproduction

- [Overall](overall.csv), [per-class](by-class.csv), [leave-one-class-out](leave-one-class-out.csv), [dated class receipts](receipt-coverage.csv), [189 independent-versus-original entries](original-vs-recomputed.csv), [machine-readable audit](audit.json).
- [Offline bank costs per class](offline-cost-by-class.csv), [cross-class cost summary](offline-cost-summary.csv), [resource peaks](peak-resources.csv), [stage diagnostics](stage-diagnostics-seconds.csv), [excluded prewarms](excluded-warmups.csv), [amortization under both scenarios](amortization.csv).
- [Source manifest](source-manifest.csv): 87 public source files, sibling commit, repository path, Git blob ID, byte count, SHA-256 and read scope. The full [original report](https://github.com/xinnan369/anomaly/blob/0b91d494c0e6650ba6dbfa3052956c8b243b1ac6/reports/TASK-021-RECOVERY-V3.md) gives historical operator context.

Prerequisites: Python ≥ 3.9, NumPy ≥ 1.22 and Git. Run from the TASK-024 delivery root with the V3 Git object already available in `V3_CHECKOUT` (this may be the same repository). No branch checkout, network, GPU, weights, original data or late-stage scores are needed:

```sh
python -B -m unittest discover -s tests/task024 -p test_efficiency_recomputation.py -v
python -B tools/task024/recompute_efficiency.py --repo V3_CHECKOUT --out results/task024/efficiency
```

The [verification log](verification.txt) records the production recomputation and negative controls. Monetary energy cost, model cold-cache latency and full from-scratch gamma charges are unmeasured, not zero.
