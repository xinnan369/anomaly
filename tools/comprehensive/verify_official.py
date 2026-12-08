"""Verify completed official artifacts without taking any GPU slot."""
import argparse
from pathlib import Path

from tools.comprehensive.collect import METRICS, MODELS, OFFICIAL_KEYS, PROTOCOL
from tools.comprehensive.offline import enable_offline
from tools.comprehensive.resources import REPO, RELEASE, UPSTREAM, WEIGHT
from vicad_syn.experiment import check, digest, read_json, write_json


def verified(path, record):
    check(path.stat().st_size == record["bytes"] and digest(path) == record["sha256"],
          f"saved artifact does not match its receipt: {path}")


def verify_group(root, category, model, cell, upstream):
    train_dir = root / "train" / model / category
    eval_dir = root / "evaluation" / model / category
    train = read_json(train_dir / "status.json")
    evaluation = read_json(eval_dir / "status.json")
    source = read_json(train_dir / "config.json")
    eval_source = read_json(eval_dir / "config.json")
    synergy = read_json(eval_dir / "synergy.json")
    check(train == cell["train"] and evaluation == cell["evaluation"] and train["status"] == evaluation["status"] == "PASS",
          "official progress does not reflect final receipts")
    check(source["release_revision"] == eval_source["release_revision"] == RELEASE
          and source["upstream_revision"] == eval_source["upstream_revision"] == UPSTREAM
          and source["weight_sha256"] == eval_source["weight_sha256"] == WEIGHT
          and source["attention_mode"] == eval_source["attention_mode"] == "official"
          and source["cfg_sha256"] == eval_source["cfg_sha256"] == digest(upstream / source["cfg_path"])
          and source["class"] == eval_source["class"] == category
          and source["protocol"] == eval_source["protocol"] == "M2AD-Synergy"
          and source["seed"] == eval_source["seed"] == 42, "official provenance changed")
    epochs = read_json(train_dir / "epochs.json")
    steps_per_epoch = 290 if category == "Dice" else 300
    check(len(epochs) == 100 and all(row["epoch"] == i and row["iteration"] == i * steps_per_epoch
                                   for i, row in enumerate(epochs, 1))
          and train["epochs_completed"] == 100 and train["optimization_steps"] == 100 * steps_per_epoch
          and not train["oom"] and not train["nonfinite"], "official training is incomplete")
    checkpoint = train["final_checkpoint"]
    verified(train_dir / checkpoint["path"], checkpoint)
    check(checkpoint["sha256"] == evaluation["evaluation_checkpoint_sha256"] == synergy["checkpoint_sha256"],
          "evaluation used a different checkpoint")
    check(synergy["epoch"] == 100 and synergy["model"] == model and synergy["class"] == category
          and not synergy["nonfinite"], "invalid official metric receipt")
    prediction = read_json(eval_dir / "predictions.json")
    objects = 69 if category == "Holder" else 70
    raw, fused = prediction["raw"], prediction["fused"]
    check(raw["anomaly_scores.npy"]["shape"] == [objects * 120]
          and fused["view_instance_anomaly_scores.npy"]["shape"] == [objects * 12]
          and fused["object_instance_anomaly_scores.npy"]["shape"] == [objects]
          and evaluation["fusion_crosscheck"]["views"] == objects * 12
          and evaluation["fusion_crosscheck"]["objects"] == objects, "fused counts differ from release")
    for scope, receipt in prediction.items():
        for name, record in receipt.items():
            verified(eval_dir / scope / name, record)
    for item in train["weights"]:
        verified(train_dir / item["path"], item)
    logs = {phase: digest(root / "logs" / f"{category}-{model}-{phase}.log") for phase in ("train", "evaluation")}
    point = dict(zip(METRICS, (synergy["metrics_pct"][name] for name in OFFICIAL_KEYS), strict=True))
    check(all(0 <= value <= 100 for value in point.values()), "non-finite or invalid official metric")
    return {"status": "PASS", "model": model, "category": category, "seed": 42, "updates": 100 * steps_per_epoch,
            "objects": objects, "fused_views": objects * 12, "checkpoint_sha256": checkpoint["sha256"],
            "configuration_sha256": source["cfg_sha256"], "prediction_sha256": digest(eval_dir / "predictions.json"),
            "metrics": point, "log_sha256": logs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "upstream", "output"):
        parser.add_argument("--" + key, type=lambda p: Path(p).resolve(), required=True)
    args = parser.parse_args()
    check(not args.output.exists() and not args.output.is_relative_to(REPO), "new external follow-up required")
    enable_offline()
    progress = read_json(args.root / "official-progress.json") or {}
    rows = {}
    for category in read_json(PROTOCOL)["baseline_order"]:
        for model in MODELS:
            key = f"{category}/{model}"
            cell = progress.get(key, {})
            if cell.get("status") == "PASS":
                rows[key] = verify_group(args.root, category, model, cell, args.upstream)
                print(f"{key}: PASS", flush=True)
            else:
                rows[key] = {"status": cell.get("status", "INCOMPLETE")}
    write_json(args.output, {"release_revision": RELEASE, "upstream_revision": UPSTREAM, "groups": rows})


if __name__ == "__main__":
    main()
