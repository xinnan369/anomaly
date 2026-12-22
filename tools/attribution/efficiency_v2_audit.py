"""TASK-021 V2 independent audit for public, de-identified timing tables only."""
import argparse
import csv
from hashlib import sha256
import io
import json
import math
from pathlib import Path
import re

from . import efficiency_audit as v1

CLASSES, METHODS, N, FIELDS = v1.CLASSES, v1.METHODS, v1.N, v1.FIELDS
SHAPE = ((32, 32), (32, 31), (31, 32), (31, 31))
BATCH = 20
FILES = ("latency.csv", "budgets.json", "timings.json",
         "bank-bindings.json", "bank-gate-bindings.json")
SHA = re.compile(r"[0-9a-f]{64}\Z")


def require(ok, why):
    if not ok:
        raise ValueError("AUDIT V2: " + why)


def strict_equal(actual, expected):
    """JSON-safe recursive identity that does not accept True or 1.0 as int key 1."""
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, list):
        return (len(actual) == len(expected) and
                all(strict_equal(x, y) for x, y in zip(actual, expected)))
    if isinstance(expected, dict):
        return (set(actual) == set(expected) and
                all(strict_equal(actual[k], v) for k, v in expected.items()))
    return actual == expected


def read_gamma(repo):
    root = "results/multi_illumination_residual"
    out = {}
    for c in CLASSES:
        rows = json.loads(v1.public_blob(repo, f"{root}/{c}-design.json"))
        require(type(rows) is list and len(rows) == 12, "frozen gamma view count")
        for j, row in enumerate(rows):
            for p, bank in enumerate(row["bank"][:4]):
                gamma = float(bank["gamma"])
                require(math.isfinite(gamma) and gamma > 0, "invalid historical gamma")
                out[c, j, p] = gamma
    require(len(out) == 10 * 12 * 4, "incomplete historical gamma")
    return out


def keys_for(plan, category, method):
    return [[j, p, list(lamps)] for j in range(12)
            for p, lamps in enumerate(plan[category, j][method]) if lamps]


def plan_trace(plan, c, m):
    keys = keys_for(plan, c, m)
    flat = [[j, p, lamp] for j, p, lamps in keys for lamp in lamps]
    require(len(flat) % BATCH == 0, "plan does not make full batches")
    return {
        "reads": 120, "encoded": len(flat),
        "batch_shapes": [[20, 3, 448, 448] for _ in range(len(flat)//BATCH)],
        "encode_batches": [flat[i:i+20] for i in range(0, len(flat), 20)],
        "match_keys": keys, "reference_keys": keys,
        "referenced_bytes": sum(v1.npy_bytes(len(lamps), p) for _, p, lamps in keys),
    }


def check_binding_table(got, plans, gamma):
    """Bind ordered method-local library files to their public contracts."""
    require(type(got) is dict and set(got) == set(CLASSES), "bank category keys")
    for c in CLASSES:
        require(type(got[c]) is dict and set(got[c]) == set(METHODS), "bank method keys")
        for m in METHODS:
            keys = keys_for(plans, c, m)
            rows = got[c][m]
            require(type(rows) is list and len(rows) == len(keys), "bank row count")
            for row, (j,p,lamps) in zip(rows, keys):
                require(type(row) is dict and set(row) == {
                    "view", "phase", "lamps", "shape", "bytes", "sha256", "gamma"}, "bank row schema")
                want = dict(view=j,phase=p,lamps=lamps,shape=[18,len(lamps),*SHAPE[p],768],
                            bytes=v1.npy_bytes(len(lamps),p))
                require(all(strict_equal(row[k], v) for k,v in want.items()),
                        "bank key, shape or serialized byte mismatch")
                require(type(row["sha256"]) is str and SHA.fullmatch(row["sha256"]), "bank NPY SHA-256")
                require(type(row["gamma"]) in (float,int) and row["gamma"] == gamma[c,j,p],
                        "bank gamma mismatch")
        require(strict_equal(got[c]["B"], got[c]["P"]), "B/P shared bank mismatch")


def check_trace(actual, expected, bindings):
    for key in ("reads", "encoded", "batch_shapes", "encode_batches", "match_keys",
                "reference_keys", "referenced_bytes"):
        require(key in actual and strict_equal(actual[key], expected[key]), "request " + key + " mismatch")
    require(strict_equal(actual.get("reference_blob_sha256"), [r["sha256"] for r in bindings]),
            "request reference bank substitution")
    require(strict_equal(actual.get("reference_sizes"), [r["bytes"] for r in bindings]),
            "request reference file sizes mismatch")
    require(all(type(actual.get(k)) is int and actual[k] >= 0
                for k in ("allocated","reserved","host_rss")) and
            actual["reserved"] >= actual["allocated"] and actual["host_rss"] > 0,
            "impossible memory counters")


def check_tables(rows, budgets, bindings, gate, plans, gamma):
    check_binding_table(bindings, plans, gamma)
    check_binding_table(gate, plans, gamma)
    require(strict_equal(bindings, gate), "bench bank differs from validated gate bank")
    require(type(budgets) is dict and set(budgets) == set(CLASSES) and
            all(type(budgets[c]) is list and len(budgets[c]) == N[c]*25 for c in CLASSES),
            "budget table cardinality")
    trace = {(c,m): plan_trace(plans,c,m) for c in CLASSES for m in METHODS}
    times = {(c,i,m): {} for c in CLASSES for i in range(N[c]) for m in METHODS}
    cursor = dict.fromkeys(CLASSES,0)
    stream = iter(rows)
    for c,i,r,p,m in v1.position_sequence():
        row = next(stream,None)
        require(row is not None and set(row) == set(FIELDS), "missing/malformed timing row")
        require(tuple(row[k] for k in FIELDS[:5]) == (c,str(i),str(r),str(p),m),
                "timing identity/order mismatch")
        want = trace[c,m]
        got = budgets[c][cursor[c]]
        require(type(got) is dict, "budget row schema")
        check_trace(got,want,bindings[c][m])
        require(row["reads"] == str(got["reads"]) and row["encoded"] == str(got["encoded"]),
                "timing row contradicts observed budget")
        t = float(row["seconds"])
        require(math.isfinite(t) and t>0 and r not in times[c,i,m], "invalid/duplicate elapsed")
        times[c,i,m][r] = t
        cursor[c] += 1
    require(next(stream,None) is None and sum(cursor.values())==1475 and
            all(len(v)==5 for v in times.values()), "extra/missing elapsed row")
    return times


def audit(repo, directory):
    plan, gamma = v1.read_plan(repo), read_gamma(repo)
    raw = {n:(directory/n).read_bytes() for n in FILES}
    rows = csv.DictReader(io.StringIO(raw["latency.csv"].decode("utf-8")))
    require(rows.fieldnames == list(FIELDS), "timing CSV header")
    budgets, claimed, bindings, gate = (json.loads(raw[n]) for n in FILES[1:])
    actual = v1.reduce_statistics(check_tables(rows,budgets,bindings,gate,plan,gamma))
    v1.compare_claim(actual,claimed)
    return {
        "status":"PASS", "inputs_sha256":{n:sha256(b).hexdigest() for n,b in raw.items()},
        "schedule_rows_verified":1475, "deployment_banks_verified":50, "paired_statistics":actual,
        "scope":"Independent public consistency check for observed keyed trace, bank identity and timing; no proof of hardware activity or asset replay.",
    }


def synthetic_fixture(repo, directory):
    """Write isolated synthetic fixtures; never use for scientific evidence."""
    import copy
    from . import efficiency_stats

    directory = Path(directory)
    require(directory.is_dir() and not any(directory.iterdir()), "synthetic directory must be empty")
    plan, gamma = v1.read_plan(repo), read_gamma(repo)
    banks = {c:{} for c in CLASSES}
    for c in CLASSES:
        for m in METHODS:
            banks[c][m] = [
                dict(view=j,phase=p,lamps=lamps,shape=[18,len(lamps),*SHAPE[p],768],
                     bytes=v1.npy_bytes(len(lamps),p),gamma=gamma[c,j,p],
                     sha256=sha256(repr((c,"B" if m=="P" else m,j,p,lamps)).encode()).hexdigest())
                for j,p,lamps in keys_for(plan,c,m)
            ]
    budgets = {c:[] for c in CLASSES}
    rows = []
    for c,i,r,p,m in v1.position_sequence():
        tr = plan_trace(plan,c,m)
        bs = banks[c][m]
        budgets[c].append(dict(tr,allocated=4,reserved=8,host_rss=16,
                               reference_blob_sha256=[x["sha256"] for x in bs],
                               reference_sizes=[x["bytes"] for x in bs]))
        t = {"A":2,"B":5,"P":6,"C20":6.9,"B40":10}[m] + 0.009 * (i+r+p)
        rows.append(dict(zip(FIELDS,(c,i,r,p,m,t,tr["reads"],tr["encoded"]))))
    with (directory/FILES[0]).open("x",encoding="utf-8",newline="") as output:
        writer = csv.DictWriter(output,fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    data = {FILES[1]: budgets, FILES[2]: efficiency_stats.summarize(rows),
            FILES[3]:banks, FILES[4]:copy.deepcopy(banks)}
    for name,obj in data.items():
        with (directory/name).open("x",encoding="utf-8",newline="\n") as output:
            json.dump(obj,output,allow_nan=False,separators=(",",":"))
            output.write("\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    parser.add_argument("--repo",type=Path,default=Path.cwd())
    args = parser.parse_args(argv)
    print(json.dumps(audit(args.repo,args.directory),indent=2,allow_nan=False))


if __name__ == "__main__":
    main()
