"""Synthetic fixtures only. No raw history, scores or labels."""

import hashlib
import inspect
import os
import tempfile
import unittest
from unittest.mock import patch
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch

from tools.attribution import recover017 as a, audit017 as audit
from tools.attribution import connected_reconstruction as f

CUT = f.read(f.F / "thresholds.json")


class Recovery(unittest.TestCase):
    def test_bands(self):
        logs = defaultdict(list)
        rng = np.random.default_rng(420170)
        for c, raw in sorted(CUT.items()):
            self.assertNotIn("J", raw)
            cut = a.thresholds(raw)
            self.assertEqual(len(cut), 9)
            gp = np.arange(77).reshape(1, 1, 7, 11) // 11
            high = np.broadcast_to(np.arange(11), gp.shape).copy()
            high[gp == 6] = 0
            values = np.array([0, raw["A"], raw["B"], 1])
            data = {k: rng.choice(values, gp.shape) for k in f.METHODS}
            data["R"] = np.minimum(data["R"], data["J"])
            with self.assertRaisesRegex(KeyError, "J"):
                f.mechanisms(c, data, high, gp, raw, defaultdict(list))
            f.mechanisms(c, data, high, gp, cut, logs)
            for z in logs["mechanism"][-270:]:
                band = {
                    "positive": [0],
                    "7px": [6],
                    "7-14px": [5],
                    "far": [3, 4],
                    "abnormal_empty_view": [2],
                    "normal": [1],
                }[z["band"]]
                lo, hi = (
                    (0, 10) if z["lamps"] == "all" else map(int, z["lamps"].split("-"))
                )
                idx = np.isin(gp, band) & (high >= lo) & (high <= hi)

                def positions(k):
                    return set(
                        np.flatnonzero(idx & (data[k] > raw["B" if k == "B" else "A"]))
                    )

                x, p, j = map(positions, (z["method"], "P", "J"))
                self.assertEqual(
                    [
                        z[k]
                        for k in ("n", "K", "added", "cleared", "added_J", "cleared_J")
                    ],
                    [idx.sum(), len(x), len(x - p), len(p - x), len(x - j), len(j - x)],
                )
        audit.check_bands(logs["mechanism"])
        for bad in [dict(A=0, B=1, P=1), dict(A=0, B=np.nan, P=0), {}]:
            with self.assertRaises(ValueError):
                a.thresholds(bad)

    def test_boundary(self):
        macro = defaultdict(
            lambda: dict(point=0.01, low=0.01, adjusted_low=0.01, wins=10, undefined=0)
        )
        near = [
            dict(category=c, target=0.5, radius=7, method=k, near_fpr=int(k == "P"))
            for c in CUT
            for k in "PR"
        ]
        total = dict(
            R_TP=10,
            M_TP=1,
            P_TP=2,
            R_norm_domains=1,
            P_norm_domains=2,
            R_domains=1,
            J_domains=2,
        )
        for far, expect in [
            (40041, "GO_CONNECTED_EXPLORATORY"),
            (40042, "STOP_SPATIAL_COST"),
        ]:
            self.assertEqual(
                f.decide(
                    macro,
                    near,
                    [dict(difference=0.01)] * 10,
                    dict(total, far_delta=far),
                )[1],
                expect,
            )

    def test_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with (
                patch.object(f, "gate", return_value="virtual"),
                patch.object(f, "ROOT", root),
                patch.object(f, "DEVICE", torch.device("cuda")),
                patch.object(f, "Guard", side_effect=KeyError("J")),
            ):
                with self.assertRaisesRegex(NameError, "traceback") as err:
                    f.main("test")
                self.assertIsInstance(err.exception.__context__, KeyError)
            for value, status in [
                (KeyError("J"), "BLOCKED_IMPLEMENTATION"),
                (FileNotFoundError(), "BLOCKED_ASSET"),
            ]:
                try:
                    raise value
                except Exception as e:
                    self.assertEqual(a.receipt(root, {}, e, None)["status"], status)
                    with (
                        patch.object(a, "save", side_effect=OSError()),
                        self.assertRaises(type(e)),
                    ):
                        a.persist(root, {}, e, None)
                        raise
            with (
                patch.object(a, "remote", return_value="synthetic"),
                patch.object(a, "START", root / "ticket"),
            ):
                with self.assertRaises(ValueError):
                    a.claim("synthetic", root)
                (root / "ticket").touch()
                with self.assertRaises(ValueError):
                    a.claim("synthetic", root / "new")
            with self.assertRaises(FileNotFoundError):
                f.verified(root, Path("absent"), {}, {})

    def test_inference(self):
        # The candidate producer sees native and lamp scores only.
        for fn in (f.inference, f.lights):
            args = set(inspect.signature(fn).parameters)
            self.assertFalse(
                args
                & {
                    "target",
                    "m",
                    "y",
                    "threshold",
                    "cuts",
                    "cut",
                    "labels",
                    "masks",
                    "ids",
                }
            )
        rng = np.random.default_rng(420170)
        base = rng.random((1, 10, 32, 32), dtype=np.float32)
        d = f.mm.design(base, 0, 0)
        groups = f.mm.validate(d)[0]
        ys = [f.mm.lift(base)[..., *f.mm.slot(i)] for i in (1, 2, 3)]
        avg = base.mean(1)
        raw = {
            k: np.repeat(x.reshape(1, 1, -1), 12, axis=1)
            for k, x in [("A", avg), ("B", f.average(avg, ys, groups))]
        }
        assigned = [
            dict(
                category="virtual",
                view_index=j,
                phase=p,
                lamps=" ".join(map(str, g + 1)),
            )
            for j in range(12)
            for p, g in zip("hvd", groups)
        ]
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "lamps.npz"
            np.savez(p, **dict(zip("01234", [base, *ys, avg])))
            with (
                patch.object(f, "source", return_value=p),
                patch.object(f, "read", return_value=[dict(design=d, high=0.9)] * 12),
            ):
                data, _, _ = f.inference(
                    "virtual",
                    "test",
                    raw,
                    {},
                    assigned,
                    SimpleNamespace(check=lambda: None),
                    defaultdict(list),
                )
            np.testing.assert_array_equal(
                np.sort(data["R"].reshape(12, -1)), np.sort(data["Q"].reshape(12, -1))
            )

    def test_backend(self):
        f.DEVICE = torch.device(os.environ["RECOVERY_DEVICE"])
        self.assertEqual(f.DEVICE.type, "cuda")
        torch.cuda.set_device(f.DEVICE)
        c = "Bird"
        # Identical synthetic parent scores. A single isolated positive is highest.
        ids = ["synthetic0", "synthetic1"]
        x = np.zeros((2, 12, 224, 224), np.float32)
        x[1, 0, 100, 100] = 1
        data = {k: x.copy() for k in f.METHODS}
        m = x > 0
        y = np.array([0, 1])
        logs = defaultdict(list)
        w = f.p2.bootstrap_weights(y, f.rng(420123, 0), 10000)
        regs = f.rr.st.surfaces(m)
        sizes = f.de.totals(m, y, y.astype(bool), regs)
        hist = [
            dict(
                category=c,
                identity=u,
                score=j,
                threshold=0.5,
                trigger=j,
                label=j,
                **{
                    k: sizes[k][j, 1]
                    for k in ("pixels", "nonempty", "all", "tiny", "small", "large")
                },
            )
            for j, u in enumerate(ids)
        ]

        def rows(p):
            if p == f.P / "objects.csv":
                return hist
            if p.name.startswith("test-objects"):
                return [
                    dict(identity=u, method="M0", raw_score=j)
                    for j, u in enumerate(ids)
                ]
            if p.name.startswith("test-effects"):
                return [
                    dict(method=k, metric=met, point=1)
                    for k in f.METHODS
                    for met in ("AP", "pro30", "pro05")
                ]
            if p.name == "test-near.csv":
                return [
                    dict(category=c, method="P", target=l, radius=r, near=0, near_fpr=0)
                    for l in (0.5, 0.75, 0.9)
                    for r in (7, 14)
                ]
            if p.name.startswith("test-area"):
                return [
                    dict(identity=u, method=k, K=j, TP=j)
                    for j, u in enumerate(ids)
                    for k in f.METHODS
                ]
            if p.name.startswith("test-views"):
                return [
                    dict(
                        identity=u,
                        method=k,
                        view=v,
                        K=j * (v == 0),
                        TP=j * (v == 0),
                        domains=j * (v == 0),
                    )
                    for j, u in enumerate(ids)
                    for k in "PJI"
                    for v in range(12)
                ]
            raise AssertionError(p)

        def read(p):
            if p == f.B / "thresholds.json":
                return {c: [{"object": 0.5}]}
            if p.name == "assets.json":
                return dict(
                    masks=[
                        dict(
                            category=c,
                            mask_sha256=hashlib.sha256(m.tobytes()).hexdigest(),
                        )
                    ]
                )
            raise AssertionError(p)

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            target = folder / "virtual.npz"
            np.savez(target, objects=ids, masks=m, labels=y, metadata=m.any((2, 3)))
            with (
                patch.object(f, "read", side_effect=read),
                patch.object(f, "rows", side_effect=rows),
            ):
                block = f.test_score(
                    c,
                    0,
                    ids,
                    data,
                    np.zeros_like(x),
                    target,
                    a.thresholds(CUT[c]),
                    w,
                    logs,
                    SimpleNamespace(check=lambda: None),
                )
            self.assertEqual(logs["AP-identity"][0]["direct"], 0)
            for k in f.METHODS:
                for metric in ("AP", "pro30", "pro05"):
                    np.testing.assert_allclose(block[k, metric], 1)
            # Exercise the unchanged aggregate function with synthetic boundary totals.
            # No case-level fixture is reused as real historical evidence.
            totals = defaultdict(list)
            totals["population"] = [
                dict(
                    n=699,
                    normal=200,
                    abnormal=499,
                    views=8388,
                    pixels=420876288,
                    positive=88383,
                    regions=5681,
                    tiny=5645,
                    fp=20,
                    fn=94,
                    normal_alert=181,
                )
            ]
            totals["area"] = [
                dict(category=c, method=k, K=5581054, TP=v, domains=1, label=0)
                for k, v in zip("PJMR", [69136, 69226, 68716, 69136])
            ]
            totals["views"] = [dict(category=c, method="J", TP_loss_bound=366)]
            totals["near"] = [
                dict(
                    category=cat,
                    target=0.5,
                    method=k,
                    radius=r,
                    near_fpr=0.1,
                    near=n if cat == "Bird" else 0,
                )
                for cat in CUT
                for k in "PR"
                for r, n in [(7, 109421), (14, 116211)]
            ]
            state = f.output("test", {cat: block.copy() for cat in CUT}, totals, folder)
            self.assertEqual(state, "STOP_CONNECTED_AP")
            a.dump(folder, totals)
            self.assertGreater(audit.check_effects(folder), 0)
            a.dump(folder, {"mechanism": logs["mechanism"]})
            self.assertEqual(len(f.rows(folder / "test-mechanism.csv")), 270)
