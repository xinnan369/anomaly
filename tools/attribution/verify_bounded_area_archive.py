"""Read-only TASK-015 delivery audit; never open raw or external test data."""
import hashlib
import json

from tools.attribution.verify_bounded_area import R, read


def main():
    stage = "test"
    seal = json.loads((R / "test-seal.json").read_text(encoding="utf-8"))
    for name, digest in seal["outputs"].items():
        # Git checkouts on Windows may change only line endings.
        raw = (R / name).read_bytes().replace(b"\r\n", b"\n")
        assert hashlib.sha256(raw).hexdigest() == digest, name

    macro = {(v["method"], v["metric"]): v for v in read(R / "test-effects-macro.csv")}
    def metric(method, name, column):
        return float(macro[method, name][column])

    eps = 1e-12
    checks = {
        "normal_pixel": metric("C-P", "pixel", "high") <= .001 + eps,
        "normal_footprint": metric("C-P", "footprint", "high") <= .05 + eps,
        "primary_recall": metric("C-Bcal", "recall", "point") >= .005 - eps
                          and metric("C-Bcal", "recall", "lower975") > 0,
        "primary_AP": metric("C-P", "AP", "lower975") > -.002,
        "recall": metric("C-P", "recall", "point") >= .005 - eps,
        **{m: metric("C-P", m, "low") >= -.01 - eps for m in ("tiny", "pro30", "pro05")},
        "M_recall": metric("C-M", "recall", "low") > -.002,
        "M_pixel": metric("C-M", "pixel", "high") <= .001 + eps,
        "F_recall": metric("C-F", "recall", "point") > 0,
    }
    keys = [("C-P", m) for m in ("pixel", "footprint", "AP", "recall", "tiny", "pro30", "pro05")]
    keys += [("C-Bcal", "recall"), ("C-M", "recall"), ("C-M", "pixel"), ("C-F", "recall")]
    checks["defined"] = all(int(macro[k]["undefined"]) == 0 for k in keys)
    areas = {}
    for path in sorted(R.glob("test-area-*.csv")):
        areas.update({(v["category"], v["identity"], v["method"]): v for v in read(path)})
    cs = {k[:2]: v for k, v in areas.items() if k[2] == "C"}
    assert len(cs) == 699
    checks["relaxation"] = (
        any(int(v["K"]) != int(areas[(*k, "C0")]["K"]) for k, v in cs.items())
        and any(int(v["KA"]) < int(v["L"]) and int(v["addedTP"]) > 0 for v in cs.values())
    )
    loo = read(R / "test-leave-class.csv")
    assert len(loo) == 10
    checks["distributed"] = min(float(v["C-P"]) for v in loo) >= .5 * metric("C-P", "recall", "point") - eps
    expected = {v["check"]: bool(int(v["passed"])) for v in read(R / f"{stage}-decision.csv")}
    assert checks == expected, (checks, expected)
    order = (
        (("defined",), "INCONCLUSIVE"),
        (("normal_pixel", "normal_footprint"), "STOP_NORMAL_FOOTPRINT"),
        (("primary_recall", "primary_AP"), "STOP_BOUNDED_AREA_PRIMARY"),
        (("recall", "tiny", "pro30", "pro05"), "STOP_BOUNDED_AREA_GUARDRAIL"),
        (("M_recall", "M_pixel", "F_recall"), "INCONCLUSIVE_ADDED_VALUE"),
        (("relaxation",), "INCONCLUSIVE_RELAXATION"),
        (("distributed",), "LIMITED_SINGLE_CATEGORY"),
    )
    state = next((s for ks, s in order if not all(checks[k] for k in ks)), "GO_BOUNDED_AREA_EXPLORATORY")
    assert state == seal["status"], (state, seal["status"])
    print(f"{len(seal['outputs'])} sealed outputs, {len(checks)} decisions verified: {state}")


if __name__ == "__main__":
    main()
