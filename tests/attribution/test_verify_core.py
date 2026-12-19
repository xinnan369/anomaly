"""CPU controls using only generated tensors, never experimental arrays."""

import unittest
from itertools import combinations

import numpy as np
import torch
from scipy.ndimage import map_coordinates
from sklearn.metrics import average_precision_score

from tools.attribution import fixed_area_math as area, miispr, miispr_math as mm
from tools.attribution import verify_core as audit
from tools.comprehensive.prototype import score_prototype
from vicad_refinement.model import estimate_prototypes, residuals
from vicad_syn.models.predictor import Predictor


def vector(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def nominal_groups():
    return [np.array([6, 3, 7]), np.array([2, 5, 0]), np.array([8, 1, 4, 9])]


class CoreValidation(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(420180)
        torch.manual_seed(420180)
        torch.set_num_threads(2)

    def test_prototypes_and_residuals(self):
        bank = self.rng.normal(size=(12, 10, 3, 4, 32))
        idx = np.repeat(np.arange(2), 6)
        expected = np.stack([vector(vector(bank[idx == i]).mean(0)) for i in (0, 1)])
        x = torch.tensor(bank, dtype=torch.float32)
        actual = estimate_prototypes(x, torch.tensor(idx), 2)
        np.testing.assert_allclose(actual.numpy(), expected, atol=1e-6, rtol=0)
        # Changing other views must not influence this view's reference.
        z = x.clone()
        z[6:] *= -1
        self.assertTrue(
            torch.equal(actual[0], estimate_prototypes(z, torch.tensor(idx), 2)[0])
        )
        feat = torch.tensor(
            self.rng.normal(size=(2, 10, 3, 4, 32)), dtype=torch.float32
        )
        direct = ((vector(feat.double().numpy()) - expected) ** 2).sum(-1)
        for last in (True, False):
            scores = score_prototype(feat, actual, last_layer=last)
            np.testing.assert_allclose(
                scores.numpy(),
                direct[:, :, -1] if last else direct.mean(2),
                atol=1e-6,
                rtol=0,
            )

    @torch.no_grad()
    def test_shared_defect_and_heldout_target(self):
        # Initial prediction head has zero last layer: an exact nine-source mean control.
        pred = Predictor(channels=8, hidden=4, heads=3).eval()
        clean = torch.zeros(1, 10, 3, 2, 8)
        clean[..., 0] = 1
        for n in (1, 10):
            x = clean.clone()
            x[:, :n, :, 0, 0] = 0
            x[:, :n, :, 0, 1] = 1
            fields, _, _, _ = residuals(x, pred, clean)
            self.assertEqual(float(fields["C_normal"][0, 0, 0]), 2.0)
            self.assertEqual(
                float(fields["B_multilayer"][0, 0, 0]), 2.0 if n == 1 else 0.0
            )
            self.assertEqual(
                float(fields["D_combined"][0, 0, 0]), 2.0 if n == 1 else 1.0
            )
            self.assertTrue((fields["D_combined"][..., 1] == 0).all())
        # Make prediction heads nontrivial without training or loading weights.
        for head in pred.heads:
            head.output[-1].weight.normal_()
        z = torch.randn(1, 10, 3, 8)
        for mode in ("full", "first", "last"):
            fixed = pred(z, mode)
            for i in range(10):
                changed = z.clone()
                changed[:, i] = -z[:, i]
                self.assertTrue(
                    torch.equal(pred(changed, mode)[:, :, i], fixed[:, :, i])
                )

    def test_light_local_match(self):
        # Explicit squared distance oracle, all 25 legal-offset cases, 17/18 references.
        b = miispr.unit(torch.randn(18, 10, 5, 5, 768).half())
        for fit in (True, False):
            q = b if fit else miispr.unit(torch.randn(3, 10, 5, 5, 768).half())
            got = miispr.match(q, b, 0.07, fit)[0]
            for i, lamp, y, x in [
                (0, 0, 0, 0),
                (1, 9, 4, 4),
                (2, 3, 2, 2),
                (1, 4, 4, 0),
                (0, 6, 0, 4),
                (len(q) - 1, 5, 1, 3),
            ]:
                ref = b[:, lamp].double().numpy()
                left = q[i, lamp, y, x].double().numpy()
                vals = []
                for j in range(18):
                    if fit and j == i:
                        continue
                    for r, c in np.ndindex(5, 5):
                        if max(abs(r - y), abs(c - x)) > 2:
                            continue
                        vals.append(
                            np.sum((left - ref[j, r, c]) ** 2)
                            + 0.07 * ((r - y) ** 2 + (c - x) ** 2) / 4
                        )
                self.assertLessEqual(abs(float(got[i, lamp, y, x]) - min(vals)), 2e-6)

    def test_only_same_lamp_and_legal_offset(self):
        # Exact match one patch away. A distractor in a different lamp or outside the
        # radius cannot win. Reversing the legal displacement leaves the penalty fixed.
        q = torch.zeros(1, 10, 6, 6, 3)
        q[..., 0] = 1
        b = torch.zeros(18, 10, 6, 6, 3)
        b[..., 1] = 1
        b[:, 1] = q[0, 1]
        b[0, 0, 5, 5] = q[0, 0, 0, 0]
        self.assertEqual(float(miispr.match(q, b, 0.125)[0][0, 0, 0, 0]), 2)
        for shift in [-1, 1]:
            bank = b.clone()
            bank[7, 0, 2 + shift, 2] = q[0, 0, 0, 0]
            self.assertEqual(
                float(miispr.match(q, bank, 0.125)[0][0, 0, 2, 2]), 0.125 / 4
            )

    def test_twenty_image_geometry(self):
        groups = nominal_groups()
        base = self.rng.random((1, 10, 32, 32), dtype=np.float32)
        shifted = [
            self.rng.random((1, 10, h, w), dtype=np.float32)
            for h, w in ((32, 31), (31, 32), (31, 31))
        ]
        got = area.average(base.mean(1), shifted, groups)
        # Independent inverse mapping per image on half-patch nodes, using SciPy.
        iy, ix = np.indices((63, 63))
        expected = []
        for stack, lamps, (dx, dy) in zip(
            [base] + shifted, [range(10)] + groups, [(0, 0), (1, 0), (0, 1), (1, 1)]
        ):
            for lamp in lamps:
                coords = [(iy - dy) / 2, (ix - dx) / 2]
                expected.append(
                    map_coordinates(
                        stack[0, lamp].astype(float), coords, order=1, mode="nearest"
                    )
                )
        self.assertEqual(len(expected), 20)
        np.testing.assert_allclose(got[0], np.mean(expected, 0), atol=2e-7, rtol=0)
        for i, group in enumerate(groups):
            shifted[i][:, np.setdiff1d(range(10), group)] = 1e4
        np.testing.assert_array_equal(got, area.average(base.mean(1), shifted, groups))

    def test_every_budget_and_ties(self):
        for n in range(2, 10):
            for _ in range(12):
                a, b = self.rng.integers(0, 4, size=(2, n))
                p = area.transfer(a, b)
                np.testing.assert_array_equal(np.sort(a), np.sort(p))
                # Independent stable ordering and exhaustive constrained maximum.
                order = sorted(range(n), key=lambda i: (b[i], a[i], i))
                self.assertEqual(p[order].tolist(), sorted(a))
                for t in range(-1, 4):
                    k = int((a > t).sum())
                    self.assertEqual(int((p > t).sum()), k)
                    self.assertEqual(
                        sum(b[p > t]),
                        max(sum(b[list(sel)]) for sel in combinations(range(n), k)),
                    )

    def test_rank_can_help_or_hurt(self):
        # The same two response peaks, with the truth at either one. No masks used
        # to generate scores. This is an analytic control, not a DINO simulation.
        groups = nominal_groups()
        base = np.zeros((1, 10, 32, 32), np.float32)
        base[:, :, 5, 5] = 0.08
        ys = [
            np.zeros((1, 10, h, w), np.float32)
            for h, w in ((32, 31), (31, 32), (31, 31))
        ]
        ys[2][0, groups[2], 20, 20] = 1
        proxy = mm.lift(base)
        null = [proxy[..., *mm.slot(s)] for s in (1, 2, 3)]
        a, b, s = [
            mm.pixels(v.reshape(1, -1))[0]
            for v in (
                base.mean(1),
                area.average(base.mean(1), ys, groups),
                area.average(base.mean(1), null, groups),
            )
        ]
        p, u = area.transfer(a, b), area.transfer(a, s)
        for z in (u, p):
            self.assertEqual(int((a > 0.04).sum()), int((z > 0.04).sum()))
        for center, better in [(146, True), (38, False)]:
            mask = np.zeros_like(a, dtype=bool)
            mask[center - 1 : center + 3, center - 1 : center + 3] = True
            ap = [average_precision_score(mask.ravel(), z.ravel()) for z in (a, u, p)]
            tp = [int((z[mask] > 0.04).sum()) for z in (a, u, p)]
            self.assertTrue(
                (ap[2] > max(ap[:2]) and tp[2] > max(tp[:2]))
                if better
                else (ap[2] < min(ap[:2]) and tp[2] < min(tp[:2]))
            )
            print(
                "synthetic center, K, AP and TP (A,U,P)",
                center,
                int((a > 0.04).sum()),
                ap,
                tp,
            )

    def test_coverage_and_object_disagreement(self):
        ids = ("up", "down", "missing", "same")
        left = ("0.75", "0.4", "", "0.50000000000001")
        right = ("0.45", "0.6", "", "0.50")
        objs, areas = {}, {}
        for i, u in enumerate(ids):
            for k, vals, tp in [("P", left, [0, 1, 0, 1]), ("A", right, [1, 0, 0, 1])]:
                objs[u, k] = dict(ap=vals[i])
                areas[u, k] = dict(L=int(u != "missing"), TP=tp[i])
        s = audit.object_pair(objs, areas, ids, "P", "A", "generated")
        self.assertEqual(s["n"], 3)
        self.assertEqual(s["net_tp"], 0)
        for field in ["ap_up_tp_down", "ap_down_tp_up", "ap_tie_tp_tie"]:
            self.assertEqual(s[field], 1)
        objs["missing", "P"]["ap"] = "0"
        with self.assertRaisesRegex(ValueError, "empty mask"):
            audit.object_pair(objs, areas, ids, "P", "A", "generated")

    def test_paired_estimate_mismatch(self):
        ab = {}
        rows = []
        for c in audit.CATS:
            for pair in ("B2 B1", "B4 B2", "B6 B4", "B7 B4"):
                left, right = pair.split()
                for metric in ("I-AUROC", "O-AUROC"):
                    for k in (left, right):
                        ab.setdefault((c, k), {})[metric] = float(k[1])
                    rows.append(
                        dict(
                            category=c,
                            left=left,
                            right=right,
                            metric=metric,
                            seed="42",
                            valid_draws="2000",
                            family_size="80",
                            delta_pp=ab[c, left][metric] - ab[c, right][metric],
                            lower_95_pp=-5,
                            upper_95_pp=5,
                            simultaneous_lower_pp=-8,
                            simultaneous_upper_pp=8,
                        )
                    )
        audit.check_pairs(ab, rows)
        with self.assertRaisesRegex(ValueError, "coverage"):
            audit.check_pairs(ab, rows[:-1])
        rows[-1]["delta_pp"] *= -1
        with self.assertRaises(ValueError):
            audit.check_pairs(ab, rows)

    def test_pairing_guards(self):
        with self.assertRaises(ValueError):
            audit.keyed([dict(id=1), dict(id=1)], "id")
        with self.assertRaises(ValueError):
            audit.describe([0.01] * 9)
        y = np.array([0, 1, 0, 1, 1])
        w = audit.draws(0, y)
        for label in (0, 1):
            self.assertTrue(np.all(w[:, y == label].sum(1) == (y == label).sum()))
        # Paired zero under any shared weights.
        self.assertTrue(np.all(w @ (y - y) == 0))
