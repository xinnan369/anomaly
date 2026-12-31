# TASK-025C runner (local, offline, private)

The driver keeps intake, normal-only fitting/calibration, label-blind prediction, one-time mask unblind, and scoring distinct. No network or package installation is performed. The data-source acquisition and license gate is external and mandatory. All real stages remain unexecuted until authorized identical archive copies exist, the exact protocol/code commit is checked out, and the normal metadata checks pass. Use an isolated private SSD workspace outside the repository.

**Synthetic dry run** (CPU only): from repository root, with a local PyTorch interpreter, run

    python -B -m tools.task025c.run synthetic --workspace <new-private-synthetic-dir> --synthetic-no-score

Then an existing NumPy/SciPy interpreter, using identical source files:

    python -B -m tools.task025c.run synthetic-score --workspace <same-synthetic-dir>

Four test objects (2 normal, 2 anomalous) per synthetic category; 10 fit and 6 calibration normals; all nine groups, six methods; native mock matching-distance grids; evaluation subgrid 23x23 for runtime only. This is not a GPU or real feature-encoder test. The P transfer is recomputed on this synthetic subgrid. The synthetic truth is written only after per-item prediction seal; all scoring uses 10,000 paired draws. The separate custody synthetic unit tests exercise the complete required 108-light raw directory layout, official 10/6/38 counts and normal/test separation. Missing-group, shape error, manifest drift, receipt replay and sealed-data alteration tests verify fail-closed behavior.

**Real workflow** from the exact frozen repository checkout (all commands use the same private workspace and code snapshot; substitute authorized paths):

    python -B -m tools.task025c.run intake --workspace <new-private-dir> --gear <verified-gear.tar.gz> --screw <verified-screw.tar.gz> --commit <full-frozen-protocol-commit>
    python -B -m tools.task025c.run fit --workspace <private-dir> --model-code <existing-exact-dinov2-checkout> --weights <existing-exact-checkpoint>
    python -B -m tools.task025c.run predict --workspace <private-dir> --model-code <same-checkout> --weights <same-checkpoint>
    python -B -m tools.task025c.run unblind --workspace <private-dir> --gear <same-verified-archive> --screw <same-verified-archive>
    python -B -m tools.task025c.run score --workspace <private-dir> --out <public-aggregate-output-dir>

Use local Blackwell-compatible PyTorch for fit/predict; existing CPU NumPy/SciPy environment for score. Verify exact hashes from the deployed repository protocol/code commit before invoking intake, which does not open test mask pixels. Model identity is independently locked by method.py. Fit-only replay includes direct re-encoding the canonical six-lamp group and checking exact cache token and distance equality; fail closed on mismatch. All groups recompute group-specific gamma and distances using normal bank and separately frozen design. C/R read only selected phase keys independently. Physical test feature cache encodes 48 per item/view; different logical budget and repeated distance matching are disclosed. Frozen calibrations and groups are hashed before prediction. Per-object NPZ and receipts reside only in private workspace. Resume predict verifies prior file receipts and refuses to overwrite completed or unreceipted objects. Preserve and quarantine corrupt/incomplete files before fixed-hash recovery. Never use masks or scores to change a group, threshold, alignment or subset. Unblind verifies all expected groups/methods/images then executes once; a failed unblind is recorded and requires evidence-preserving repair, not post-test design changes. Store all true per-item files privately. Only aggregate.json and lamp_budget.csv/svg may be considered for publication after review; no raw/anonymous frames, masks, maps, raw outputs, hashes linked to individual items or private paths are uploaded.

Exact 224x224 AP bootstrap may be CPU/memory intensive; it must not be approximated or reduced to the synthetic grid on real data. Establish actual resource requirements on real authorized input and retain incomplete/failure logs. Real results, actual GPU peak test allocation, complete end-to-end CUDA performance, dataset actual structure and any source discrepancy remain unverified until that gate passes.

