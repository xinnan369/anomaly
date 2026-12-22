"""TASK-020 §1: independent finite-design reconstruction from sealed fit tables.

For balanced s, sum(s)=0. In the Hilbert space of FP64 aligned 63×63
interaction maps over the fit objects and nodes, use mean inner products.
Writing d_ij=||W_i-W_j||² gives -sum_{i<j} s_i*s_j*d_ij/100 =
||sum_i s_i W_i/10||². E(s_i*s_j)=-1/9 for distinct lamps, so the
uniform balanced mean is sum(d_ij)/900.

Under a fixed matching, orientation signs e_r are independent Rademachers.
For pair differences U_r=W_i-W_j, Q=(sum||U_r||² +
2 sum_{r<t} e_r*e_t*<U_r,U_t>)/100. Products for distinct pair
indices are orthogonal even when sharing one index; Var(Q) =
4 sum_{r<t}<U_r,U_t>² / 10000. For ordered pairs (i,j),(k,l), the
inner product is (d_il+d_jk-d_ik-d_jl)/2. Every balanced assignment
has 5! matching-orientation preimages (one bijection of its positive
lamps to its negative lamps, then the unique required orientation).
Thus uniform matching and independent orientations give a uniform
balanced assignment: 5!/(945*32)=1/252. Direction atoms form a finite
design distribution, not replicate data or independent evidence about AP.
"""
from __future__ import annotations

import csv
from functools import lru_cache
import gzip
from itertools import combinations, product
import io
import json
import math

import numpy as np


CATEGORIES = (
    "Bird", "Car", "Cube", "Dice", "Doll", "Holder", "Motor", "Ring", "Teapot", "Tube",
)
LAMPS = tuple(range(1, 11))
EDGES = tuple(combinations(LAMPS, 2))
BALANCED = tuple(combinations(LAMPS, 5))
DIRECTIONS = tuple(product((-1, 1), repeat=5))
PHASES = ("O", "H", "V", "D")
PLUS = {"C": ("O", "D"), "H": ("O", "H"), "V": ("O", "V")}
FIT = "results/complementary_phases/normal-v1/fit/"
INPUTS = tuple(FIT + name for name in (
    "slices.json",
    *(c + ".json" for c in CATEGORIES),
    *(c + "-errors.csv" for c in CATEGORIES),
))
FROZEN_SEED = 420190
SYNTHETIC_SEED = 420200
TOL = 1e-10
FIT_COUNT = 18
VIEWS = 12
NODE_FIELDS = ("E_C", "E_R", "E_H", "E_V", "C20", "H20", "V20", "R20", "D20", "Cflip")
FIT_FIELDS = NODE_FIELDS + tuple("pixel_" + m for m in NODE_FIELDS[4:])
FIT_HEADER = ("category", "index", "view") + FIT_FIELDS


def _need(condition, detail):
    if not condition:
        raise ValueError("TASK-020 design: " + detail)


def _real(x):
    return type(x) in (int, float) and math.isfinite(x)


@lru_cache(maxsize=None)
def matchings(lamps=LAMPS):
    """Canonical undirected perfect matchings in lexicographic order."""
    if not lamps:
        return ((),)
    first, *rest = lamps
    return tuple(((first, mate),) + tail for mate in rest
                 for tail in matchings(tuple(x for x in rest if x != mate)))


def _left_sum(seq):
    # The TASK-019 freeze used Python 3.11's left fold; newer builtin sum
    # may use compensation and cannot select/list ties for this protocol.
    out = 0.0
    for a in seq:
        out += a
    return out


def _ranking(costs):
    return sorted((_left_sum(costs[e] for e in pairs), pairs) for pairs in matchings())


def _costs(raw):
    _need(isinstance(raw, list) and len(raw) == len(EDGES) and
          all(_real(x) and x >= 0 for x in raw), "invalid distances")
    return dict(zip(EDGES, map(float, raw), strict=True))


def _distance(costs, i, j):
    return 0.0 if i == j else costs[tuple(sorted((i, j)))]


def pair_variance(costs, pairs):
    terms = []
    for (i, j), (k, l) in combinations(pairs, 2):
        dot = math.fsum((_distance(costs, i, l), _distance(costs, j, k),
                         -_distance(costs, i, k), -_distance(costs, j, l))) / 2.0
        terms.append(dot * dot)
    return 4.0 * math.fsum(terms) / 10000.0


def _positive(pairs, signs):
    return tuple(sorted(i if s == 1 else j for (i, j), s in zip(pairs, signs, strict=True)))


def _paired_atoms(pairs):
    return tuple(_positive(pairs, signs) for signs in DIRECTIONS)


def _integer_q(costs, positives=BALANCED):
    """Exact ordering/ties of the archived binary distances, even across designs.

    Every float64 d is a ratio with a power-of-two denominator. Scale all
    d to their maximum denominator; each Q is then a signed integer over a
    shared positive divisor. Convert only for MSE output and moments.
    """
    nums = [float(costs[e]).as_integer_ratio() for e in EDGES]
    scale = max(d for _, d in nums)
    integers = [x * (scale // d) for x, d in nums]
    units = {}
    for positive in positives:
        p = set(positive)
        units[positive] = sum(x if ((i in p) != (j in p)) else -x
                              for (i, j), x in zip(EDGES, integers, strict=True))
    return units, 100 * scale


def _moments(a):
    return dict(mean=float(np.mean(a)), sd=float(np.std(a, ddof=0)),
                max=float(np.max(a)), p95=float(np.quantile(a, .95, method="linear")))


def _rank(x, a):
    return dict(below=sum(t < x for t in a), equal=sum(t == x for t in a),
                above=sum(t > x for t in a))


def _comparison(a, b):
    # "Win" is the paired design having lower error. Sample independently
    # over all atoms, including both signs of every global flip.
    win = tie = loss = 0
    for p in a:
        for r in b:
            win += p < r
            tie += p == r
            loss += p > r
    return dict(win=win, tie=tie, loss=loss)


def _rng(ci, view, stream):
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(
        [FROZEN_SEED, ci, view, stream]
    )))


def _cuts(positive, plus):
    positive = set(positive)
    return [[i, p] for i in LAMPS for p in PHASES if ((i in positive) == (p in plus))]


def _frozen_design(d, family, ci, view):
    label = f"{CATEGORIES[ci]}/{view}/{family}"
    _need(isinstance(d, dict) and set(d) == {
        "family", "class_index", "view", "costs", "edges", "best", "second",
        "ties", "pairs", "signs", "selected",
    }, f"{label}: design fields")
    _need(d["family"] == family and type(d["class_index"]) is int and d["class_index"] == ci
          and type(d["view"]) is int and d["view"] == view and
          d["edges"] == [list(e) for e in EDGES], f"{label}: design ordering")
    costs = _costs(d["costs"])
    ranked = _ranking(costs)
    (best, pairs), (second, _) = ranked[:2]
    _need(d["pairs"] == [list(e) for e in pairs], f"{label}: best or lexical tie break")
    _need(_real(d["best"]) and d["best"] == best and _real(d["second"]) and
          d["second"] == second, f"{label}: ordered matching objective")
    _need(type(d["ties"]) is int and d["ties"] == sum(x == best for x, _ in ranked),
          f"{label}: exact matching ties")
    signs = tuple(2 * int(s) - 1 for s in _rng(ci, view, 0).integers(0, 2, 5, dtype=np.int64))
    _need(isinstance(d["signs"], list) and all(type(s) is int for s in d["signs"]) and
          d["signs"] == list(signs) and d["selected"] == _cuts(_positive(pairs, signs), PLUS[family]),
          f"{label}: sign or ordered selected slices")
    return costs, pairs, signs


def _cut_checks(cuts, locked, random_pos):
    pos = {family: _positive(pairs, signs) for family, (_, pairs, signs) in locked.items()}
    expected = {family + "20": _cuts(pos[family], PLUS[family]) for family in PLUS}
    expected["R20"] = _cuts(random_pos, PLUS["C"])
    expected["D20"] = _cuts(LAMPS, PLUS["C"])
    expected["Cflip"] = _cuts(set(LAMPS) - set(pos["C"]), PLUS["C"])
    _need(cuts == expected, "frozen slice table/order mismatch")
    for name, cut in expected.items():
        _need(len(cut) == 20 and len({(i, p) for i, p in cut}) == 20 and
              all(sum(i == lamp for i, _ in cut) == 2 for lamp in LAMPS),
              f"{name}: two distinct phase slices per lamp")
        counts = tuple(sum(p == phase for _, p in cut) for phase in PHASES)
        _need(counts == ((10, 0, 0, 10) if name == "D20" else (5, 5, 5, 5)),
              f"{name}: phase counts")
    return pos


def _read_fit_errors(src, category):
    raw = src.bytes(FIT + category + "-errors.csv")
    reader = csv.reader(io.StringIO(raw.decode("utf-8"), newline=""), strict=True)
    fields = tuple(next(reader, ()))
    _need(fields == FIT_HEADER, f"{category}: fit error columns/order")
    values = np.empty((VIEWS, FIT_COUNT, len(FIT_FIELDS)), dtype=np.float64)
    count = 0
    for row in reader:
        view, index = divmod(count, FIT_COUNT)
        _need(view < VIEWS and len(row) == len(fields) and
              row[:3] == [category, str(index), str(view)], f"{category}: fit row order/count")
        data = np.asarray(row[3:], dtype=np.float64)
        _need(np.isfinite(data).all() and (data >= 0).all(), f"{category}: invalid fit MSE")
        values[view, index, :] = data
        count += 1
    _need(count == VIEWS * FIT_COUNT, f"{category}: missing fit rows")
    return values


def _json(src, path):
    def unique(pairs):
        out = {}
        for k, v in pairs:
            _need(k not in out, f"{path}: duplicate JSON key")
            out[k] = v
        return out

    def reject(_):
        raise ValueError(f"{path}: non-finite JSON number")

    return json.loads(src.bytes(path), object_pairs_hook=unique, parse_constant=reject)


def _write(path, rows):
    def write(stream):
        writer = csv.DictWriter(stream, rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    if path.suffix == ".gz":
        with path.open("wb") as raw:
            with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as zipper:
                with io.TextIOWrapper(zipper, encoding="utf-8", newline="") as stream:
                    write(stream)
    else:
        with path.open("w", encoding="utf-8", newline="") as stream:
            write(stream)


def _distribution(costs, pairs):
    units, divisor = _integer_q(costs)
    paired_pos = _paired_atoms(pairs)
    _need(len(set(paired_pos)) == 32 and len(units) == 252, "orientation enumeration")
    lp = [units[pos] for pos in paired_pos]
    lr = list(units.values())
    _need(all(v == units[tuple(i for i in LAMPS if i not in p)] for p, v in units.items()),
          "global sign-flip invariance")
    qp = np.asarray([x / divisor for x in lp], dtype=np.float64)
    qr = np.asarray([x / divisor for x in lr], dtype=np.float64)
    _need(np.isfinite(qr).all() and float(np.min(qr)) >= -TOL, "invalid squared-error distribution")
    return units, divisor, paired_pos, lp, lr, qp, qr


def _ratio(num, den):
    return num / den if den > 0 else None


def synthetic_validation():
    """Archive direct-node numerical errors for seed 420200; no file inputs."""
    rng = np.random.Generator(np.random.PCG64(SYNTHETIC_SEED))
    base = rng.normal(size=(10, 3, 63, 63))
    field = rng.normal(size=(3, 63, 63))
    correlated = np.linspace(-1, 1, 10)[:, None, None, None] * field + 1e-5 * base
    extrema = np.asarray([-1, *([0] * 8), 1], dtype=np.float64)
    samples = dict(
        seeded=base, correlated=correlated,
        identical=np.broadcast_to(field, base.shape),
        one_light=np.r_[1., np.zeros(9)][:, None, None, None] * field,
        tail_counterexample=extrema[:, None, None, None] * np.ones_like(field),
    )
    out = {}
    for name, w in samples.items():
        distances = {(i, j): float(np.mean(np.square(w[i-1] - w[j-1]))) for i, j in EDGES}
        optimal, pairs = _ranking(distances)[0]
        _, _, _, _, _, a, b = _distribution(distances, pairs)
        direct = []
        for s in BALANCED:
            coef = np.asarray([1 if i in s else -1 for i in LAMPS], dtype=np.float64)
            direct.append(float(np.mean(np.square(np.einsum("l,l...->...", coef, w) / 10))))
        results = dict(
            node_Q_max_absolute_error=float(np.max(np.abs(b - direct))),
            paired_mean_absolute_error=abs(float(np.mean(a)) - optimal / 100),
            balanced_mean_absolute_error=abs(float(np.mean(b)) - math.fsum(distances.values()) / 900),
            paired_variance_absolute_error=abs(float(np.var(a)) - pair_variance(distances, pairs)),
        )
        _need(max(results.values()) <= TOL, f"synthetic direct-oracle mismatch: {name}")
        out[name] = results
        if name == "tail_counterexample":
            _need(a.mean() < b.mean() and a.max() == b.max(), "mean/tail counterexample")
    return dict(seed=SYNTHETIC_SEED, cases=out, uniform_assignments=len(BALANCED),
                items_per_toy_case=3, nodes_per_map=63 ** 2,
                max_absolute_error=max(x for row in out.values() for x in row.values()))


def run(src, out):
    """Read only pinned small tables via src.bytes, reconstruct, validate, emit 3 CSVs."""
    all_slices = _json(src, FIT + "slices.json")
    _need(set(all_slices) == set(CATEGORIES), "slice categories")
    groups, atoms, reconciled = [], [], []
    errors = {k: 0.0 for k in (
        "paired_mean", "balanced_mean", "variance", "E_C", "E_R", "E_H",
        "E_V", "C20", "H20", "V20", "R20", "Cflip",
    )}
    view_keys = {str(i) for i in range(VIEWS)}
    for ci, category in enumerate(CATEGORIES):
        raw = _json(src, FIT + category + ".json")
        _need(isinstance(raw, dict) and set(raw) == view_keys and
              set(all_slices[category]) == view_keys, "fit view keys")
        fit = _read_fit_errors(src, category)
        for view in range(VIEWS):
            row = raw[str(view)]
            _need(set(row) == set(PLUS), "fit family keys")
            locked = {f: _frozen_design(row[f], f, ci, view) for f in PLUS}
            random_pos = tuple(sorted(int(x) for x in _rng(ci, view, 1).permutation(10)[:5] + 1))
            pos = _cut_checks(all_slices[category][str(view)], locked, random_pos)
            costs, pairs, _ = locked["C"]
            q, div, pa, lp, lr, qp, qr = _distribution(costs, pairs)
            paired = _moments(qp)
            balanced = _moments(qr)
            check = {
                "paired_mean": (paired["mean"], _left_sum(costs[p] for p in pairs) / 100),
                "balanced_mean": (balanced["mean"], _left_sum(costs.values()) / 900),
                "variance": (float(np.var(qp)), pair_variance(costs, pairs)),
            }
            expected = dict(E_C=check["paired_mean"][1], E_R=check["balanced_mean"][1],
                            C20=q[pos["C"]] / div, R20=q[random_pos] / div,
                            Cflip=q[tuple(i for i in LAMPS if i not in pos["C"])] / div)
            for f in "HV":
                d, p, _ = locked[f]
                expected["E_" + f] = _left_sum(d[e] for e in p) / 100
                num, denom = _integer_q(d, (pos[f],))
                expected[f + "20"] = num[pos[f]] / denom
            observed = {f: math.fsum(fit[view, :, j]) / FIT_COUNT
                        for j, f in enumerate(FIT_FIELDS)}
            check.update({k: (observed[k], expect) for k, expect in expected.items()})
            for k, (a, b) in check.items():
                delta = abs(a - b)
                _need(delta <= TOL, f"{category}/{view}/{k}: formula/fit reconciliation: {delta}")
                errors[k] = max(errors[k], delta)
            _need(paired["mean"] <= balanced["mean"] + TOL, "optimal mean exceeds balanced mean")
            cr, rr = _rank(q[pos["C"]], lp), _rank(q[random_pos], lr)
            cmp = _comparison(lp, lr)
            den = len(lp) * len(lr)
            groups.append(dict(
                category=category, view=view, fit_objects=FIT_COUNT, nodes_per_view=63 ** 2,
                paired_atoms=len(lp), balanced_atoms=len(lr), optimum=row["C"]["best"],
                second=row["C"]["second"], optimum_ties=row["C"]["ties"],
                **{"paired_" + k: v for k, v in paired.items()},
                **{"balanced_" + k: v for k, v in balanced.items()},
                paired_variance_analytic=check["variance"][1],
                shared_worst=int(max(lp) == max(lr)),
                frozen_C20=expected["C20"], frozen_R20=expected["R20"], frozen_Cflip=expected["Cflip"],
                frozen_C20_positive=" ".join(map(str, pos["C"])),
                frozen_R20_positive=" ".join(map(str, random_pos)),
                **{"frozen_C20_rank_" + k: v for k, v in cr.items()},
                **{"frozen_R20_rank_" + k: v for k, v in rr.items()},
                **{"paired_" + k + "_count": n for k, n in cmp.items()},
                **{"paired_" + k + "_prob": n / den for k, n in cmp.items()},
            ))
            for distribution, lst in (("paired", pa), ("balanced", BALANCED)):
                for index, p in enumerate(lst):
                    atoms.append(dict(category=category, view=view, distribution=distribution,
                                      atom=index, positive_lamps=" ".join(map(str, p)),
                                      q=q[p] / div))
            for metric in FIT_FIELDS:
                if metric in expected:
                    v = expected[metric]
                    reconciled.append(dict(category=category, view=view, metric=metric, n=FIT_COUNT,
                                           observed=observed[metric], expected=v,
                                           abs_difference=abs(observed[metric] - v)))
    _write(out / "design-groups.csv", groups)
    _write(out / "design-distributions.csv.gz", atoms)
    _write(out / "design-fit-reconciliation.csv", reconciled)
    mean = {k: math.fsum(r[k] for r in groups) / len(groups) for k in (
        "paired_mean", "paired_sd", "paired_max", "paired_p95", "balanced_mean", "balanced_sd",
        "balanced_max", "balanced_p95", "frozen_C20", "frozen_R20", "frozen_Cflip",
        "paired_win_prob", "paired_tie_prob", "paired_loss_prob",
    )}
    sign_comparison = ("lower", "equal", "higher")
    tail = {metric: dict(zip(sign_comparison, [
        sum(r["paired_" + metric] < r["balanced_" + metric] for r in groups),
        sum(r["paired_" + metric] == r["balanced_" + metric] for r in groups),
        sum(r["paired_" + metric] > r["balanced_" + metric] for r in groups),
    ], strict=True)) for metric in ("mean", "sd", "p95", "max")}
    return dict(
        groups=len(groups), candidates_per_group=945, family_rankings=len(groups) * 3,
        fit_rows=len(groups) * FIT_COUNT, paired_orientations_per_group=32,
        balanced_signs_per_group=252, distribution_rows=len(atoms),
        reconciliation_rows=len(reconciled), max_absolute_reconciliation_error=errors,
        average_of_group_statistics=mean, paired_to_balanced_mean=_ratio(
            mean["paired_mean"], mean["balanced_mean"]),
        paired_to_balanced_comparison=tail,
        shared_worst_groups=sum(r["shared_worst"] for r in groups),
        frozen_C20_lower_than_frozen_R20_groups=sum(
            r["frozen_C20"] < r["frozen_R20"] for r in groups),
        probabilities_conditioning="same fit group, independent design draws; mean over 120 groups",
        synthetic_validation=synthetic_validation(),
    )
