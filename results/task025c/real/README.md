# TASK-025C · Real, exploratory CSEM-MISD aggregates

Two official categories, 19 normal and 19 defective test objects each. All 76 objects were predicted, sealed and verified before scoring. The frozen six-lamp first orientation is the only primary comparison. The previous aborted intake/prediction status files are historical records, not substitutes for these results.

|File|Purpose|
|---|---|
|[primary.csv](primary.csv)|Two pre-registered contrasts, in percentage points; ordinary 95% and Bonferroni 97.5% intervals.|
|[class_effects.csv](class_effects.csv)|All 18 category-by-lamp-group AP differences in percentage points.|
|[budget.csv](budget.csv) · [curve](lamp_budget.svg)|108 rows: class Pixel AP in percent, fixed lamp groups and logical encoding budget. The curve uses only first orientations, macro-averaged across classes; not measured wall-clock speed.|
|[lamp_budget.csv](lamp_budget.csv)|Original runner budget table; **AP is a fraction**, unlike budget.csv. P is derived from A and B, not a sixth separately encoded model.|
|[direction_sensitivity.csv](direction_sensitivity.csv)|First/min/max macro AP (%) over the prescribed rotations; not independent replicates.|
|[mechanism.csv](mechanism.csv)|Normal-fitted Q ratio; node and pixel error relative to Full; C/R, C/B ratios.|
|[localization_risk.csv](localization_risk.csv)|Class AUPRO and background/micro-region risks at the fixed calibration threshold. AUPRO numbers are fractions; exact tied-score 8-connected trapezoid integration, not a discrete 50-bin score.|
|[object_alarm.csv](object_alarm.csv)|432 rule rows; AUROC/AP, FPR and recall are fractions. FP/TN/TP/FN refer to each rule's own diagnostic R95 point, not a deployment cutoff.|
|[aggregate.json](aggregate.json)|Exact verified scoring output, including all confusion matrices, ties, undefined counts, paired D3−D0 diagnostics, resource accounting and the independent primary recomputation.|
|[verification.json](verification.json) · [source-audit.json](source-audit.json) · [normal-intensity-audit.json](normal-intensity-audit.json) · [SHA256SUMS](SHA256SUMS)|Run evidence, verified archives, **normal-only** exposure audit and exact public-file digests.|

The curves at ≤5% or ≤1% FPR are descriptive: 19 normal test objects per category do not validate deployment-level false-alarm rates. No source images, derived product images, individual outputs or model weights are published. See the [Chinese study report](../../../reports/TASK-025C-CSEM-TRANSFER.md) and [frozen protocol](../../../instructions/TASK-025C.md).
