import csv
import gzip
import io
import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np

from tools.attribution import pairing020_design as d


def distances(w):
    return {ij: float(np.mean((w[ij[0] - 1] - w[ij[1] - 1]) ** 2))
            for ij in d.EDGES}


def direct(w, positives):
    vec = np.asarray([1 if i in positives else -1 for i in d.LAMPS], dtype=np.float64)
    return float(np.mean((np.einsum("i,i...->...", vec, w) / 10) ** 2))


def counter(*w):
    return np.asarray(w, dtype=np.float64).reshape(10, 1, 1)


class TestDesign(unittest.TestCase):
    def validate_orientations(self, w):
        costs = distances(w)
        _, best = d._ranking(costs)[0]
        u, n, orientations, _, _, pair, balanced = d._distribution(costs, best)
        independent = np.asarray([direct(w, p) for p in d.BALANCED])
        reconstructed = np.asarray([u[s] / n for s in d.BALANCED])
        self.assertLessEqual(float(np.max(np.abs(independent - reconstructed))), d.TOL)
        self.assertLessEqual(float(np.max(np.abs([direct(w, p) - q
                                                for p, q in zip(orientations, pair)]))), d.TOL)
        self.assertLessEqual(abs(float(np.mean(pair)) - math.fsum(costs[e] for e in best) / 100),
                             d.TOL)
        self.assertLessEqual(abs(float(np.mean(balanced)) - math.fsum(costs.values()) / 900), d.TOL)
        self.assertLessEqual(abs(float(np.var(pair)) - d.pair_variance(costs, best)), d.TOL)
        self.assertEqual(len(u), 252)
        self.assertEqual(len(pair), 32)
        for ss in orientations:
            self.assertEqual(u[ss], u[tuple(x for x in d.LAMPS if x not in ss)])
        return pair, balanced

    def test_full_63_squared_and_strong_correlation(self):
        rng = np.random.Generator(np.random.PCG64(d.SYNTHETIC_SEED))
        substantial = rng.normal(size=(10, 3, 63, 63))
        self.validate_orientations(substantial)
        a = rng.normal(size=(3, 63, 63))
        self.validate_orientations(np.linspace(-1, 1, 10)[:, None, None, None] * a +
                                   substantial * 1e-5)

    def test_all_equal_single_lamp_and_matching_ties(self):
        a, b = self.validate_orientations(counter(*([2] * 10)))
        self.assertTrue(np.array_equal(a, np.zeros(32)))
        self.assertTrue(np.array_equal(b, np.zeros(252)))
        a, b = self.validate_orientations(counter(1, *([0] * 9)))
        self.assertTrue(np.array_equal(a, np.full(32, .01)))
        self.assertTrue(np.array_equal(b, np.full(252, .01)))
        costs = distances(counter(0, *([0] * 9)))
        check = d._ranking(costs)
        self.assertEqual(len(check), 945)
        self.assertEqual(len({p for _, p in check}), 945)
        self.assertEqual(check[0][1], ((1, 2), (3, 4), (5, 6), (7, 8), (9, 10)))
        self.assertEqual(check[1][0], 0.)
        self.assertEqual(sum(x == check[0][0] for x, _ in check), 945)

    def test_tail_counterexample(self):
        a, b = self.validate_orientations(counter(-1, *([0] * 8), 1))
        self.assertLess(float(a.mean()), float(b.mean()))
        self.assertEqual(float(a.max()), float(b.max()))
        self.assertEqual(float(a.max()), .04)

    def test_uniform_matching_bijection_and_discrete_counts(self):
        count = dict.fromkeys(d.BALANCED, 0)
        for pp in d.matchings():
            for ss in d._paired_atoms(pp):
                count[ss] += 1
        self.assertEqual(set(count.values()), {math.factorial(5)})
        self.assertEqual(sum(count.values()), 945 * 32)
        self.assertEqual(d._comparison([0, 1], [0, 1]), {"win": 1, "tie": 2, "loss": 1})
        self.assertEqual(d._rank(0, [0, 0, 3]), {"below": 0, "equal": 2, "above": 1})
        self.assertIsNone(d._ratio(0, 0))

    def test_left_accumulation_not_compensated(self):
        self.assertEqual(d._left_sum([1.0, 2 ** -53, 2 ** -53]), 1.0)
        self.assertEqual(math.fsum([1.0, 2 ** -53, 2 ** -53]), 1.0000000000000002)

    def test_fit_row_order_and_missing(self):
        def sample(view):
            output = io.StringIO(newline="")
            w = csv.writer(output)
            w.writerow(d.FIT_HEADER)
            for v in range(d.VIEWS):
                for i in range(d.FIT_COUNT):
                    w.writerow(["Bird", i, v if view is None else view] +
                               [0] * len(d.FIT_FIELDS))
            return output.getvalue().encode()

        class Source:
            def __init__(self, data):
                self.data = data

            def bytes(self, path):
                if path != d.FIT + "Bird-errors.csv":
                    raise AssertionError(path)
                return self.data
        self.assertEqual(d._read_fit_errors(Source(sample(None)), "Bird").shape,
                         (d.VIEWS, d.FIT_COUNT, len(d.FIT_FIELDS)))
        with self.assertRaisesRegex(ValueError, "row order"):
            d._read_fit_errors(Source(sample(0)), "Bird")
        with self.assertRaisesRegex(ValueError, "missing fit rows"):
            d._read_fit_errors(Source(b"\n".join(sample(None).splitlines()[:-1])), "Bird")

    def test_synthetic_complete_run(self):
        # Ideal all-equal fit records with known zero MSE, fifty-fifty signs,
        # and a maximal 945-way pairing tie in each family. No archive I/O.
        records, slices = {}, {}
        pairs = d.matchings()[0]
        for ci, c in enumerate(d.CATEGORIES):
            groups, cuts = {}, {}
            error_csv = io.StringIO(newline="")
            writer = csv.writer(error_csv)
            writer.writerow(d.FIT_HEADER)
            for j in range(d.VIEWS):
                signs = [2 * int(k) - 1 for k in d._rng(ci, j, 0).integers(0, 2, 5)]
                random = d._rng(ci, j, 1).permutation(10)[:5] + 1
                pos = d._positive(pairs, signs)
                g = {}
                for name, p in d.PLUS.items():
                    g[name] = dict(family=name, class_index=ci, view=j, costs=[0] * 45,
                                   edges=d.EDGES, best=0, second=0, ties=945, pairs=pairs,
                                   signs=signs, selected=d._cuts(pos, p))
                groups[str(j)] = g
                cuts[str(j)] = dict(C20=g["C"]["selected"], H20=g["H"]["selected"],
                                    V20=g["V"]["selected"],
                                    R20=d._cuts(random, d.PLUS["C"]),
                                    D20=d._cuts(d.LAMPS, d.PLUS["C"]),
                                    Cflip=d._cuts(set(d.LAMPS) - set(pos), d.PLUS["C"]))
                for i in range(d.FIT_COUNT):
                    writer.writerow([c, i, j] + [0] * len(d.FIT_FIELDS))
            records[d.FIT + c + ".json"] = json.dumps(groups).encode()
            records[d.FIT + c + "-errors.csv"] = error_csv.getvalue().encode()
            slices[c] = cuts
        records[d.FIT + "slices.json"] = json.dumps(slices).encode()

        class Source:
            def bytes(self, path):
                return records[path]

        with tempfile.TemporaryDirectory() as path:
            out = Path(path)
            info = d.run(Source(), out)
            self.assertEqual(info["distribution_rows"], 34080)
            packed = out / "design-distributions.csv.gz"
            self.assertEqual(packed.read_bytes()[3:8], b"\x00" * 5)  # no name or mtime
            with gzip.open(packed, "rt", encoding="utf-8", newline="") as stream:
                rows = csv.DictReader(stream)
                self.assertEqual(next(rows)["distribution"], "paired")
                self.assertEqual(sum(1 for _ in rows), 34079)
            self.assertEqual(info["family_rankings"], 360)
            self.assertEqual(info["reconciliation_rows"], 1080)
            self.assertIsNone(info["paired_to_balanced_mean"])
            self.assertEqual(info["average_of_group_statistics"]["paired_tie_prob"], 1.0)
            self.assertEqual(info["synthetic_validation"]["seed"], d.SYNTHETIC_SEED)
            self.assertLessEqual(info["synthetic_validation"]["max_absolute_error"], d.TOL)
            bad = json.loads(records[d.FIT + "slices.json"])
            bad["Bird"]["0"]["C20"][0], bad["Bird"]["0"]["C20"][1] = (
                bad["Bird"]["0"]["C20"][1], bad["Bird"]["0"]["C20"][0],
            )
            records[d.FIT + "slices.json"] = json.dumps(bad).encode()
            with self.assertRaisesRegex(ValueError, "slice table/order mismatch"):
                d.run(Source(), out)


if __name__ == "__main__":
    unittest.main()
