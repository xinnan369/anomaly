"""Conditional E3 statistics on sealed distances only. No fitting or feature access."""

import sys
import time
import resource
import shutil
from pathlib import Path
import numpy as np
import torch
from tools.attribution import readout as r
from tools.comprehensive.offline import enable_offline

R = Path("results/layer_matching")
ROOT = Path("/mnt/e/date/task-010c")
methods = ["M4", "M8", "M12", "Mavg", "Mscale"]
read, check, save, table = r.ap.read, r.check, r.save, r.table


class Budget:
    def __init__(self):
        self.start = time.monotonic()
        self.calls = 0
        self.low = 2**60
        self.check(True)

    def check(self, refresh=False):
        if refresh:
            self.size = sum(
                p.stat().st_size for d in (ROOT, R) for p in d.rglob("*") if p.is_file()
            )
        self.calls += 1
        self.low = min(self.low, shutil.disk_usage(ROOT).free)
        self.ru = resource.getrusage(resource.RUSAGE_SELF)
        self.sec = time.monotonic() - self.start
        check(
            self.low >= 10 * 2**30
            and self.size < 20 * 2**30
            and self.ru.ru_maxrss * 1024 < 8 * 2**30
            and self.sec < 14400,
            "BLOCKED_RESOURCE",
        )

    def report(self):
        self.check(True)
        return dict(
            seconds=self.sec,
            peak=self.ru.ru_maxrss * 1024,
            allocated=torch.cuda.max_memory_allocated(),
            free=self.low,
            output=self.size,
            checks=self.calls,
            read_blocks=self.ru.ru_inblock,
            written_blocks=self.ru.ru_oublock,
        )


def evaluate(c, k, a, s, m, y, meta, groups, dist, regions, w, cut, g, logs):
    g.check(True)
    name = dict(category=c, method=k)
    maps = r.st.resize(a)
    mm = torch.as_tensor(m, device="cuda")
    x = torch.as_tensor(maps, device="cuda")
    keys, h, p, t = r.count_tables(x, torch.as_tensor(groups, device="cuda"))
    exact = r.weighted(p, t, w, g)
    row = dict(**name, ap=exact[0])
    if c in ("Bird", "Car"):
        err = abs(r.direct(maps, m, w[[0, 1, -1]]) - exact[[0, 1, -1]]).max()
        check(err < 1e-10, "direct AP")
        row["direct"] = err
    loss = (h * (np.diff(h[0], prepend=0) / h[0, -1] / h.sum(0))).sum(1)
    check(abs(loss.sum() - 1) < 1e-10 and abs(loss[0] - exact[0]) < 1e-10, "AP loss")
    for radius in (7, 14, 28):
        row.update(
            {b + str(radius): v for b, v in zip("ABCD", r.ap.project(loss, radius)[1:])}
        )
    logs["operating"].extend(
        dict(**name, **z)
        for z in r.ap.operating_rows(keys, h, np.bincount(groups.ravel(), minlength=7))
    )
    info, per, d, _, peaks = r.scales(x, mm, dist)
    row.update(info)
    for size in ("tiny", "small", "large"):
        selected = [(i, j, z) for i, j, z, b in regions if b == size]
        logs["regions"].append(
            dict(
                **name,
                size=size,
                count=len(selected),
                response=r.mean([maps[i, j].flat[z].mean() for i, j, z in selected]),
                peak_inside=r.mean([int(peaks[i, j] in z) for i, j, z in selected]),
            )
        )
    ranks = [[], []]
    near = r.blocks(groups >= 5).any((-3, -1)).reshape(a.shape)
    positive = r.blocks(m).any((-3, -1)).reshape(a.shape)
    for i, j in dist:
        v = a[i, j]
        sel = positive[i, j]
        for output, background in zip(ranks, [near[i, j], ~near[i, j]]):
            bg = v[background & ~sel]
            if bg.size:
                diff = v[sel, None] - bg
                output.extend(((diff > 0) + 0.5 * (diff == 0)).mean(1))
    row.update(rank_near=r.mean(ranks[0]), rank_far=r.mean(ranks[1]))
    views = a.max(-1)
    row["i_mask"] = r.st.binary_auc(m.any((-2, -1)), views)
    row["i_metadata"] = r.st.binary_auc(meta, views)
    pos, neg, pro = r.p2.region_histograms(maps, m, "cuda")
    normal = y == 0
    pix = (maps > cut["patch"]).mean((1, 2, 3))
    patch = (a > cut["patch"]).mean((1, 2))
    event = s > cut["object"]
    for i in range(len(y)):
        logs["objects"].append(
            dict(
                **name,
                index=i,
                label=y[i],
                score=s[i],
                pixel=pix[i],
                patch=patch[i],
                event=int(event[i]),
                within=r.mean(per[i, np.isfinite(per[i])]),
                **{f"v{j}": v for j, v in enumerate(views[i])},
            )
        )
    z = s[~normal, None] - s[normal]
    kernel = (z > 0) + 0.5 * (z == 0)
    samples = []
    for start in range(0, len(w), 128):
        g.check()
        b = w[start : start + 128].astype(float)
        u = b[:, normal] / normal.sum()
        tp = b @ pos
        fp = b @ neg
        samples.append(
            np.column_stack(
                [r.p2.integrate_histograms(tp, fp, bound) for bound in (0.3, 0.05)]
                + [
                    ((b[:, ~normal] @ kernel) * u).sum(1) / (~normal).sum(),
                    u @ pix[normal],
                    u @ event[normal],
                    u @ patch[normal],
                ]
            )
        )
        g.check()
    result = np.column_stack([exact, np.vstack(samples)])
    check(
        np.isfinite(result).all()
        and abs(result[0, 1] - pro) < 1e-10
        and abs(result[0, 3] - r.st.binary_auc(y, s)) < 1e-10,
        "histogram/AUC",
    )
    row.update(dict(zip(fields, result[0])))
    if k == "M8":
        old = next(
            q
            for q in r.ap.rows(Path("results/readout_diagnosis/metrics.csv"))
            if q["category"] == c and q["method"] == "H5"
        )
        for key in ("ap", "pro30", "pro05"):
            check(abs(row[key] - float(old[key])) <= 1e-7, "historical " + key)
    logs["metrics"].append(row)
    g.check(True)
    return result


fields = ["ap", "pro30", "pro05", "o_auc", "pixel", "object", "patch"]


def summary(samples, logs):
    intervals = []
    passed = []
    for key in ["macro", "withoutDoll"] + r.CATS:
        ids = [
            i
            for i, c in enumerate(r.CATS)
            if c == key or key == "macro" or (key == "withoutDoll" and c != "Doll")
        ]
        for ref, limit in [("M8", 0.005), ("M4", 0.002), ("M12", 0.002)]:
            d = np.stack([samples[i]["Mavg"] - samples[i][ref] for i in ids])
            avg = d.mean(0)
            for j, k in enumerate(fields):
                lo, hi = np.quantile(avg[1:, j], [0.025, 0.975])
                left, right = np.quantile(avg[1:, j], [1 / 120, 119 / 120])
                wins = int((d[:, 0, j] > 0).sum())
                intervals.append(
                    dict(
                        category=key,
                        ref=ref,
                        metric=k,
                        delta=avg[0, j],
                        positive=wins,
                        draws=len(avg) - 1,
                        lo95=lo,
                        hi95=hi,
                        lo_adj=left,
                        hi_adj=right,
                    )
                )
                if key == "macro":
                    if j == 0:
                        passed.append(avg[0, j] >= limit and wins >= 7 and left > 0)
                    elif ref == "M8" and j <= 5:
                        passed.append(
                            lo >= -0.01 if j <= 3 else hi <= (0.01 if j == 4 else 0.05)
                        )
    for k in methods:
        rows = [v for v in logs["metrics"] if v["method"] == k]
        logs["metrics"].append(
            dict(
                category="macro",
                method=k,
                **{
                    name: r.mean([v[name] for v in rows])
                    for name in rows[0]
                    if name not in ("method", "category", "direct")
                },
            )
        )
    table(R / "intervals-test.csv", intervals)
    return (
        "GO_MULTILAYER_BASELINE"
        if len(passed) == 8 and all(passed)
        else "STOP_MULTILAYER_CLAIM/REVISE"
    )


def main(attempt):
    enable_offline()
    for stage in ("fit", "calibration", "development", "test"):
        seal = read(R / (stage + "-seal.json"))
        check(seal["decision"] == "PASS", stage)
    check(attempt.isalnum(), "attempt")
    folder = ROOT / attempt
    folder.mkdir()
    g = Budget()
    try:
        source = ROOT / seal["attempt"]
        logs = {k: [] for k in ("objects", "metrics", "regions", "operating")}
        samples = []
        counts = np.zeros(9, np.int64)
        for i, c in enumerate(r.CATS):
            g.check(True)
            ids, m, y, meta, inp, raw, lamps, receipt, err = r.fetch(c)
            del inp, lamps
            groups, dist = r.ap.groups(m, y)
            regions = r.st.surfaces(m)
            counts += [
                len(ids),
                sum(y == 0),
                sum(y == 1),
                meta.size,
                m.size,
                m.sum().item(),
                len(regions),
                len(dist),
                np.count_nonzero(meta != m.any((-2, -1))),
            ]
            file = source / (c + ".npz")
            check(r.ap.sha(file) == seal["external"][file.name], "score seal")
            rng = np.random.default_rng(np.random.SeedSequence(420105).spawn(10)[i])
            w = r.p2.bootstrap_weights(y, rng, 10000)
            np.save(folder / (c + "-weights.npy"), w)
            w = np.vstack([np.ones(len(y), np.int16), w])
            cuts = read(R / "thresholds.json")[c]
            with np.load(file) as f:
                check(
                    f["ids"].tolist() == ids
                    and np.array_equal(f["M8"], raw.reshape(len(y), 12, 256)),
                    "binding",
                )
                for j in range(12):
                    g.check()
                    check(all(np.isfinite(f[k][:, j]).all() for k in methods), "view")
                    g.check()
                out = {
                    k: evaluate(
                        c,
                        k,
                        f[k],
                        f[k + "_score"],
                        m,
                        y,
                        meta,
                        groups,
                        dist,
                        regions,
                        w,
                        cuts[k],
                        g,
                        logs,
                    )
                    for k in methods
                }
            np.savez(folder / (c + "-draws.npz"), **out)
            samples.append(out)
            print(c, g.report(), flush=True)
        check(
            counts.tolist()
            == [699, 200, 499, 8388, 420876288, 88383, 5681, 3260, 1820],
            "population",
        )
        decision = summary(samples, logs)
        for k, rows in logs.items():
            table(R / ("real-" + k + ".csv"), rows)
        save(
            R / "evaluation.json",
            dict(
                decision=decision,
                counts=counts.tolist(),
                resource=g.report(),
                attempt=attempt,
                files=r.hashes(folder),
            ),
        )
        print(decision, g.report())
    except Exception as e:
        save(folder / "failure.json", dict(error=repr(e), seconds=g.sec))
        raise


if __name__ == "__main__":
    main(*sys.argv[1:])
