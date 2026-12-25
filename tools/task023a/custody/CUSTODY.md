# TASK-023A · dual-truth custody entry

This is a **new, retrospective** custody only; original TASK-023 labelprep/score entries remain closed. No new model/RGB input, fitting, scoring or threshold search occurs in these programs.

## Inputs and identity boundary

The source role is the *pinned seen-only projection* of the authoritative metadata, not a fresh mixed train/test JSON. Its previous independent source audit (48dc205b…) checked publisher metadata (7ac578bf…), 83,880 exact slot declarations, specimen labels, per-class identity files, 120 historical bindings and exclusion of 299 normal-training items. This task re-verifies the committed projection (2a04100a…), its per-view native-sharing/ledger relations, all 120 historical CSV class/view order digests, 699 item-to-anonymous HMACs and real metadata labels in the sealed prediction index order. Labels come from the official object label field, never from a foreground pixel. The class-level commitment hashes ordered 32-byte anonymous IDs followed by their uint8 label (one byte per ID). Neither IDs nor row-level commitments are public.

A new rootless network/PID/mount namespace exposes only read-only pinned metadata, original key, 5,080 staged original L8 PNG files, ten locked N arrays and the saved published provenance. It cannot read source RGB or predictions. A separate identity witness in the same single attempt has **no PNG, N array or pack**, only the same original key, seen-only source, order CSV and anonymous index. Its independent digest must match the generation receipt in all ten classes. The scorer must never mount either custodian directory, key, original metadata, or old raw source directory: expose only the signed label manifest and the arrays of accepted grids. The source input remains immutable. Root admission requires the independent pre-data commit, exact role-map/code pins, successful prediction-binding verification and no previous new-task claim. No actual invocation with example/test values is valid.

## Pixels and disposition

For each authorized physical view, verify ten exact slot records, category, original item, view coordinates, release-relative path, original byte count and SHA. Ten explicitly absent slots give an all-zero view. Ten shared lamps have one immutable physical source; resizing/OR of ten identical arrays is exactly one deterministic evaluation. Decode only single-frame 1024×1024 PNG L8, nonzero → foreground. H = use original historical BILINEAR on binary 0/255 then keep ==255. N = original fixed NEAREST on the same binary source, keep !=0. Reuse N by **byte-copying the locked N files unchanged**, with complete .npy SHA, raw bool-C bytes, ordered per-view hash chains, and direct source-to-output comparison. Do not replace a missing/bad N with a freshly generated substitute. H is also reread from actual disk. Count 8-connected components and area <196 per view. Require numerous aggregate checks but do not substitute population for class SHA. Only report differences when H and N both pass all ten classes.

Common identity/permission/prediction/source failure stops all. A disagreement that belongs only to one definition suppresses that entire definition (no partial-class ranking); lock its evidence, allow only the other verified complete definition. If neither definition is verified, preserve the details and do not score. The new one-time attempt and any errors are never reset.

## Commands

Keep all scripts in one directory under the exact names supplied; use the frozen local runtime (3.11.11 / pillow 10.4.0 / NumPy 1.26.4 / SciPy 1.13.0). Locations below are *tokens*, not private paths.

```text
<Python> -B test_custody.py
<Python> -B test_custody.py --public-canary <prior-proof> <prior-independent-source> <native-admission> <N-output-audit>
<Python> -B test_custody.py --role-toy <fresh-toy-work> <venv> <python-base>
<Python> -I -B identity_witness.py --self-test
<Python> -B custody_namespace.py real-once <locked-role-map> <independent-and-root-admission> <its-SHA256>
```

The live launcher uses the same previously tested user namespace with no effective capabilities, readonly root, no host mounts, no GPU device, and one fresh output directory per role. The native original-copy registry is read-only. Pre-data toy evidence includes one initial *synthetic-only* Python 3.10 `hashlib.file_digest` runner error (no true data opened), corrected to streaming SHA-256 before freeze; final synthetic same-entry isolation and the correctly pinned public receipts pass. Two raw roles each exit zero on the final synthetic exercise. 
