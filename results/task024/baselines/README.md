# TASK-024C | Fair historical baseline comparison

**Scope.** This is a read-only recalculation of published, frozen **category-level** tables, not another inference or scoring attempt. It uses no private identifiers, RGB, masks, weights or per-item predictions. The M²AD release (`05abc5d03167354a7ef98541236b5c0bd00abadf`) and its Synergy evaluation protocol are the dataset and protocol, not a fifth algorithm. “Strict” means the unaltered operator in the pinned M²AD reproduction, **not** numerical replication of every setting of the original method paper.

## What can be compared

**Pixel AP (%), equal category weights, on the historical 224 × 224 mask H:**

| Method and implementation | All 10 / 699 objects | Same 9 / 629 objects (Doll excluded throughout) | Doll only / 70 objects |
|---|---:|---:|---:|
| Retained P, ViT-B | 15.76569 | 15.18128 | 21.02531 |
| C20, ViT-B | 15.92735 | 15.35722 | 21.05849 |
| INP-Former, strict | 8.92654 | 6.75283 | 28.48992 |
| Dinomaly, strict | NA: incomplete | 5.49321 | NA: failed |
| Dinomaly, stabilized | NA: outside arm | NA: outside arm | 23.52040 |
| PatchCore | NA: unmeasured | NA: unmeasured | NA: unmeasured |
| AnomalyDINO | NA: unmeasured | NA: unmeasured | NA: unmeasured |

The panels contain **200 normal / 499 abnormal** (8,388 camera views), **180 / 449** (7,548) and **20 / 50** (840), respectively. Each camera view has ten acquired lamp images. The same three intersections and denominators are recomputed for every arm in [common-support.csv](common-support.csv); this includes A/B/P/C20/R20/B40 on both ViT-B/H and the independently post-hoc ViT-S/H. ViT-S/H C20 is 14.63297% on all ten and 14.37497% on the common nine. The N sensitivity mask is not used for a cross-architecture or historical baseline comparison. These are the same previously seen specimens, **not independent trials**.

Both P and C20 exceed the two historical strict baselines' macro AP on their eligible intersections. That descriptive finding is not a claim of matched-compute superiority or universal dominance: on Doll, INP-Former's AP is **28.49%**, ahead of both. The numerically stabilized Dinomaly also exceeds both on this single class. Of four preregistered outside method families, only two have any strictly usable results: **19/40 strict method–class cells**, not 40. The alternative stabilized Doll cell is separate and never counted in the 19. Do not average the nine strict Dinomaly cells with the stabilized Doll cell. Original TASK-023 remained PARTIAL with no original score; adding the authorized post-hoc TASK-023A tables does not reopen it.

## How numbers were reconstructed

1. Filter official-clean rows of the P2 common-mask per-category archive (original INP-Former and original Dinomaly). Verify `seed=42`, documented common mask, and scored-row receipt digest presence. Preserve `OFFICIAL_FAILED` and `NUMERICALLY_STABILIZED` as different identities. Use TASK-019 points for historical ViT-B; use only `mask=H` rows of the separate TASK-023A table for ViT-S.
2. For each column use exactly its prespecified category set; pool pixels **within each category** as in the source AP. Report `100 * sum(category score)/number of categories`, never pooled category pixels or object-weighted AP. An incomplete intersection yields NA; no averaging over a method-specific subset. Primary sources are fractions, percentages are multiplied by 100 once. The same rule gives the independent AUPRO@0.30 and AUPRO@0.05 columns (%, normalized integrals to the indicated false-positive rates, not a fixed-threshold PRO or a new re-integration of raw curves). Per-class values are in [class-points.csv](class-points.csv).
3. Cross-check class-wise counts for all ten H classes: object count, normals/abnormals, views, positive pixels, regions and tiny regions agree between B's cohort and S/H. The source receipts and independent sibling audit bind identity ordering and historical masks; TASK-024C did not reopen individual identities or labels. S/H and B/H resampling differ, so no cross-backbone interaction CI is calculated. Baseline AP, AUPRO and separate image/object AUROCs are different quantities: no proxy AUROC, official-paper number, fixed threshold or normal-risk operating point substitutes for AP. No new confidence intervals or independence assumptions are introduced for historical outside methods.
4. Reconcile 16 existing comparable macro rows × three metrics with the earlier archive; independently compare all ten INP-Former per-class AP values to the separately stored sklearn calculation. The deliberately labeled mixed-identity scenario in the unmodified upstream reconciliation input is ignored (and excluded from all outputs). [reconciliation.csv](reconciliation.csv) contains all 58 checks, in percentage points. See [source-manifest.json](source-manifest.json) for exact upstream commits, paths, git blobs, full SHA-256, sizes and intended use. Exact, non-identifying table snapshots under `inputs/` make the reduction offline-reproducible. Static documents in the manifest are linked, not republished.

## Fairness and reproducibility

The historical INP/Dinomaly models used the M²AD benchmark port `a606aa0e1614f23dad70da26430dd66095192141`, 224 input, a B/14-reg4 encoder, seed 42, batch 12 and 100 training epochs **per category** (30 training normals except Dice, which has 29). In contrast our frozen encoders take 448 full-field encoder inputs under their registered full-field phase construction, score at 224 and use 18 fit normals per category. C20/B/P/R20 spend 20 query encodings per camera view versus 10 for A and 40 for B40. The ten captured lamps **are not** twenty or forty independent images: query counts include repeated phase encodings. INP/Dinomaly scalar readouts (top-1%-mean vs maximum per individual frame) are not the maximum of the fused ten-lamp map. Their archived training/evaluation seconds in `inputs/historical-cost.csv` used different timing boundaries and are not comparable to V3 end-to-end times. Hence only within-backbone B/P/R20/C20 contrasts have matched nominal encoder budget; B40 is a higher-budget comparator, not evidence of equal runtime. See [fairness.csv](fairness.csv) for all axes, and [baseline-gaps.md](baseline-gaps.md) for the two outside methods, source-bound blockers and an executable future checklist with explicit workload counts.

Run from this directory using Python 3.9+ (standard library only):

```bash
python audit_baselines.py --check
python -B -m unittest -v test_audit_baselines.py
```

To regenerate deterministic CSVs and the paper's LaTeX tabular, run `python audit_baselines.py` without `--check`. The matrix lists statuses rather than converting unavailable cells to zeros. No download, CUDA initialization, training, inference or unsealing is performed by these scripts.

**中文审阅提示：** 外部基线比较是同一掩膜、同一类别交集下的描述性横比，不是等算力因果试验。Doll 原版 Dinomaly 失败，稳定版只能在 Doll 单列；低覆盖或缺证据不等于模型得零分。保留 P，不把 C20 的十类均值写成每个类别都胜出。
