"""Publish compact, hash-indexed evidence without images, weights or feature arrays."""

import argparse
import csv
import hashlib
import io
from collections import defaultdict
from pathlib import Path
from statistics import mean

from tools.attribution.analyze import read_csv
from vicad_syn.experiment import check, digest, read_json, write_json


def macro_diagnostics(object_files):
    groups = defaultdict(lambda: defaultdict(list))
    fields = (
        "roi_proxy",
        "rgb_energy",
        "roi_gain",
        "near_gain",
        "far_gain",
        "affected_lamp_gain",
        "other_lamp_gain",
    )
    for filename in object_files:
        agg = filename.stem.rsplit("-", 1)[-1]
        for row in read_csv(filename):
            key = (row["method"], agg, row["scenario"])
            groups[key][row["category"]].append(row)
    for (method, agg, scene), by_cat in groups.items():
        result = {"method": method, "light_agg": agg, "scenario": scene}
        for field in fields:
            subset = [
                [float(row[field]) for row in rows if row[field] != ""]
                for rows in by_cat.values()
            ]
            values = [mean(x) for x in subset if x]
            result[field] = mean(values) if values else None
        yield result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("runs", "summary", "log", "tests", "plot", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--failed-run", type=Path)
    args = parser.parse_args()
    hashes = {}

    def publish(name, payload):
        path = args.output / name
        check(
            not path.exists() and len(payload) < 1_000_000,
            f"artifact exists or exceeds size cap: {path}",
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
        hashes[name] = {"sha256": digest(path), "bytes": len(payload)}

    def copy(name, source, binary=False):
        data = source.read_bytes()
        publish(name, data if binary else data.replace(b"\r\n", b"\n"))

    def table(name, rows):
        rows = list(rows)
        with io.StringIO(newline="") as stream:
            writer = csv.DictWriter(
                stream, fieldnames=list(rows[0]), lineterminator="\n"
            )
            writer.writeheader()
            writer.writerows(rows)
            publish(name, stream.getvalue().encode())

    for phase in ("replay", "new"):
        folder = args.summary / phase
        for path in sorted(folder.glob("*.csv")):
            if path.name.startswith("thresholds-"):
                for aggregation in ("peak_max", "peak_mean", "top5_max", "top5_mean"):
                    table(
                        f"{phase}/{path.stem}-{aggregation}.csv",
                        (r for r in read_csv(path) if r["aggregation"] == aggregation),
                    )
            else:
                copy(f"{phase}/{path.name}", path)
        table(
            f"{phase}/diagnostics.csv",
            macro_diagnostics(sorted(folder.glob("objects-*.csv"))),
        )
    receipt = read_json(args.summary / "receipt.json")
    table(
        "costs.csv",
        (
            {"category": cat, **row}
            for cat, result in receipt["new"]["categories"].items()
            for row in result["costs"]
        ),
    )
    copy("receipt.json", args.summary / "receipt.json")
    copy("smoke.json", args.runs / "smoke.json")
    copy("tests.log", args.tests)
    copy("effects.pdf", args.plot, binary=True)

    external = {}
    failed = []
    if args.failed_run:
        failed = [
            args.failed_run / "run.log",
            args.failed_run / "exit.txt",
            args.failed_run / "main/replay/Motor/receipt.json",
        ]
        copy("first-attempt-motor.json", failed[-1])
        copy("first-attempt-exit.txt", failed[1])
    for path in (args.log, *args.runs.rglob("*"), *failed):
        if path.is_file():
            external[path.as_posix()] = {
                "bytes": path.stat().st_size,
                "sha256": digest(path),
            }
    write_json(args.output / "external-hashes.json", external)

    files = [
        *Path("tools/attribution").glob("path_fusion*.py"),
        Path("tests/attribution/test_path_fusion.py"),
        Path("instructions/TASK-007A2.md"),
        args.output / "frozen.json",
        args.output / "cases.json",
    ]
    write_json(
        args.output / "source-hashes.json",
        {
            p.as_posix(): hashlib.sha256(
                p.read_bytes().replace(b"\r\n", b"\n")
            ).hexdigest()
            for p in sorted(files)
        },
    )
    for name in ("external-hashes.json", "source-hashes.json"):
        path = args.output / name
        hashes[name] = {"sha256": digest(path), "bytes": path.stat().st_size}
    write_json(args.output / "published-hashes.json", hashes)
    print(
        f"{len(hashes)} artifacts; max {max(x['bytes'] for x in hashes.values())} bytes"
    )


if __name__ == "__main__":
    main()
