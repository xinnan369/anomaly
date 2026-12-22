# TASK-021 V3 · fixed-layout fit release witness

Authorized by [second independent review, PR #69](https://github.com/xinnan369/anomaly/pull/69#pullrequestreview-6453102343)
under #68; exact parent dc478f2705dbd792a834d2ba91d0ca8a96b3da55. V1/V2
protocol, outputs and failed dispositions remain unchanged. No training,
downloads, calibration/test sample access, historical E3 entry, Work/Codex,
merge, replacement of P or TASK-022.

The V3 entry delegates the entire development gate and benchmark to the
unchanged V2 functions and imports the unchanged runtime, packing, budget
audit, publication and statistics. Only the **normal fit release witness**
changes prospectively. The cross-row comparison (18-row leave-one vs the
two-row deployment) remains a mandatory diagnostic, not a release criterion;
V2's failure is not retrospectively a pass.

For Bird first fit view, validate all four reused B40 FP16 payloads against
013 public sealed digests. Check all 18-row full leave-one output against
the sealed fit per-lamp arrays, and independently compare each actual
deployment subgroup (A, B/P shared, C20, B40) with the full-bank feature
projection and 18-row same-layout outputs. Verify gamma and frozen C20
design. Retain all normal fit rows and mask self from historical leave-one.
No unverified reference or archive.

A separate fit deployment witness excludes the first query from all 17
normal reference candidates, repeats one fixed allowed reference to keep
18 columns as in V2, and keeps the actual reference order for both arms.
The independent oracle uses the old matching function with two copies of
the first query and the full 10-lamp bank; select its first row then
project the fixed keys. Under-test arm independently reads its actual
subgroup NPY and calls unchanged V2 zero-row/odd-lane matcher. No extra
real query encode; the duplicate query exists only in the untimed fit
oracle. Same-layout per-lamp and native grid difference ≤2e−6.
Record all cross-layout deviations and maxima locations; write each result
before enforcing its guard. Do not select algorithms based on development.

If fit passes, commit its sanitized receipt and code digest binding.
Run the original 50 independent development checks (all 12 views of the
first item in every class for five methods), unchanged native/63²/lamps
2e−6 and 224² 1e−5, plus P order/multiset/area. Only upon complete pass
and exact gate/benchmark library bindings execute 59×5×5 timed requests,
10,000 paired specimen draws, actual budget audit and cost/figure
conversion. Validate shared/unknown costs; report 30% target honestly.
At first actual guard failure preserve evidence, do not retry or tune.
Output directories are new and isolated; reuse only verified V2 B40 fit
bank, never transfer its raw data. Report results in original draft PR.

Use `python -B -m tools.attribution.efficiency_v3_run` probe/gate/bench,
with --reuse-fit only at probe and --gate on bench, alongside the
existing logical root, --repo, --out and pinned --commit arguments.
