"""Package read-only audits, paired gap tables, and selected descriptive cases."""
import argparse
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from tools.attribution.analyze import CATEGORIES, METHODS, PROTOCOL, REPO, auc, csv_write, read_csv
from tools.comprehensive.offline import enable_offline
from vicad_syn.experiment import check, digest, read_json, write_json


def published_receipts():
    old = read_json(REPO / "results/baselines/metrics/run-index.json")["runs"]
    new = read_json(REPO / "results/comprehensive_evaluation/evidence/official-verification.json")["groups"]
    return {(row["class"], METHODS[row["model"]]): row["predictions"]
            for row in old if row["training_provenance"] == "CLEAN_CONTINUOUS"} | {
        (row["category"], METHODS[row["model"]]): row["arrays"] for row in new.values()
    }


def predictions_binding(category, audit, early, recent, receipts):
    root = early / "evaluations" if category in CATEGORIES[:4] else recent / "evaluation"
    for model, method in METHODS.items():
        record = audit["official"][method]
        if record["status"] != "PASS":
            check(category == "Doll" and model == "dinomaly", "unexpected absent baseline")
            continue
        path = root / model / category / "predictions.json"
        check(digest(path) == record["predictions_receipt_sha256"]
              and read_json(path) == receipts[category, method], "raw/fused receipts differ from published evidence")


def complete_scores(rows, audit):
    scores = defaultdict(lambda: defaultdict(list))
    by_method = defaultdict(list)
    for row in rows:
        key = row["object"], int(row["object_anomaly"])
        method = row["method"]
        scores[method][key].append(float(row["score"]))
        by_method[method].append(row)
    objects, diagnostics, cases = [], [], []
    active = {}
    score_audit = audit["vicad"] | {k: v for k, v in audit["official"].items() if v["status"] == "PASS"}
    for method, instances in scores.items():
        check(all(len(x) == 12 for x in instances.values()), "object missing views")
        points = [np.mean(x) for x in instances.values()]
        labels = [key[1] for key in instances]
        check(abs(auc(labels, points) - score_audit[method]["object_auroc"]) < 1e-5, "object score is not stable")
        for key, point in zip(instances, points, strict=True):
            objects.append({"category": rows[0]["category"], "method": method, "object": key[0],
                            "object_anomaly": key[1], "score": point})
        view_points = np.array([float(item["score"]) for item in by_method[method]])
        check(np.array_equal(rankdata(view_points), rankdata(2 * view_points))
              and np.array_equal(rankdata(points), rankdata(2 * np.array(points))),
              "uniform scaling changed rank")
        known = [x for x in by_method[method] if x["object_anomaly"] == "1" and x["mask_label"] == "0"]
        normal = [x for x in by_method[method] if x["object_anomaly"] == "0"]
        diagnostics.append({"category": rows[0]["category"], "method": method, "normal_views": len(normal),
                            "ng_views_with_empty_evaluation_mask": len(known), "normal_score_over_q95": rate(normal),
                            "empty_mask_ng_score_over_normal_view_q95": rate(known), "uniform_scaling_rank_invariant": True})
        active[method] = rank_contrast(by_method[method])
    if "B6" in active:
        for official in METHODS.values():
            if official not in active:
                continue
            deltas = [(active[official][k][0] - active["B6"][k][0], k) for k in active["B6"]]
            value, key = max(deltas)
            _, first = active["B6"][key]
            _, second = active[official][key]
            cases.append({"category": first["category"], "official": official, "object": key[0], "object_anomaly": key[1],
                          "view": key[2], "visible_lights": first["visible_lights"], "area_pct": first["area_pct"],
                          "B6_fg_minus_bg": first["fg_minus_bg"], "official_fg_minus_bg": second["fg_minus_bg"],
                          "within_method_percentile_gap": value})
    return objects, diagnostics, cases


def rate(rows):
    return sum(int(x["over_normal_view_q95"]) for x in rows) / len(rows) if rows else None


def rank_contrast(rows):
    kept = [row for row in rows if row["mask_label"] == "1" and np.isfinite(float(row["fg_minus_bg"]))]
    ranks = rankdata([float(row["fg_minus_bg"]) for row in kept]) / len(kept)
    return {(row["object"], row["object_anomaly"], row["view"]): (rank, row)
            for rank, row in zip(ranks, kept, strict=True)}


def summarize_gaps(rows):
    data = {row["method"]: row for row in rows}
    metrics = ("O-AUROC", "I-AUROC", "AUPRO")
    return [{"category": rows[0]["category"], "official": method, **{f"B6_{m}": data["B6"][m] for m in metrics},
             **{f"official_{m}": data[method][m] for m in metrics},
             **{f"B6_minus_official_{m}_pp": float(data["B6"][m]) - float(data[method][m])
                if data[method][m] else None for m in metrics}} for method in METHODS.values()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("attribution", "development", "task002", "official", "output"):
        parser.add_argument("--" + name, type=lambda v: Path(v).resolve(), required=True)
    args = parser.parse_args()
    enable_offline()
    check(not args.output.is_relative_to(REPO), "summary must be external until reviewed")
    args.output.mkdir(parents=True, exist_ok=False)
    combined, audits, splits, files = defaultdict(list), {}, {}, {}
    published = published_receipts()
    protocol = digest(PROTOCOL)
    for category in CATEGORIES:
        folder = args.attribution / category
        audit = read_json(folder / "audit.json")
        check(audit["status"] == "PASS" and audit["protocol_sha256"] == protocol, "unbound attribution output")
        predictions_binding(category, audit, args.task002, args.official, published)
        audits[category] = audit
        for name in ("gaps", "lights", "dilution", "resolution", "pairing", "failures"):
            path = folder / (name + ".csv")
            if path.exists():
                combined[name].extend(read_csv(path))
        combined["baseline-gaps"].extend(summarize_gaps(read_csv(folder / "gaps.csv")))
        detail = folder / "views.csv"
        objects, diagnostics, cases = complete_scores(read_csv(detail), audit)
        csv_write(args.output / (category + "-objects.csv"), objects)
        combined["normal-region"].extend(diagnostics)
        combined["rank-cases"].extend(cases)
        files[category] = {"views_csv_sha256": digest(detail),
                           "objects_csv_sha256": digest(args.output / (category + "-objects.csv"))}
        if category in CATEGORIES[:4]:
            normal = args.development / category
            split = read_json(normal / "split-proof.json")
            check(split["status"] == "PASS" and split["protocol_sha256"] == protocol, "unbound development output")
            splits[category] = split
            combined["development"].extend(read_csv(normal / "development.csv"))
            files[category]["development_objects_csv_sha256"] = digest(normal / "development-objects.csv")
    for name, rows in combined.items():
        if rows:
            csv_write(args.output / (name + ".csv"), rows)
    write_json(args.output / "asset-audit.json", {"status": "PASS", "source_assets_read_only": True,
               "experimental_resource_download_bytes": 0, "new_training_runs": 0, "network_guard": "Python audit hook",
               "download_scope": "experiment processes; GitHub PR metadata and authorized publication are separate",
               "base_parent": "18deedcab43895bfedc6f865bd93ec7309a2231d",
               "protocol_commit": "ca0d359520eca54e96fca920ae6615561673811e", "protocol_sha256": protocol,
               "seed": 42, "categories": audits, "external_detail_hashes": files})
    write_json(args.output / "normal-splits.json", splits)


if __name__ == "__main__":
    main()
