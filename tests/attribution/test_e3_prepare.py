import gzip
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from tools.attribution import e3_prepare as e, e3_ledger as ledger


class Preparation(unittest.TestCase):
    def test_old_real_entry_denied(self):
        with self.assertRaises(e.run.Block):
            e.run.run("test", None, None, None)

    def test_manifest_and_order(self):
        ids = ["s0", "s1"]
        order = e.identity_digest(ids)
        with self.assertRaises(ValueError):
            e.identity_digest(ids[:1]*2)
        inputs = {m: ["synthetic", m] for m in e.METHODS}
        maps = dict.fromkeys(e.METHODS, np.zeros((2, 12, 224, 224), np.float32))
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root).resolve() / "pred"
            seal = e.seal_predictions(folder, "Bird", maps, 2, order, inputs)
            with self.assertRaises(FileExistsError):
                e.seal_predictions(folder, "Bird", maps, 2, order, inputs)
            def verify(h=order, c="Bird"):
                return e.verified_maps(folder, c, seal, h, inputs)
            for h, c in [(order, "Car"), (e.identity_digest(ids[::-1]), "Bird")]:
                with self.assertRaises(ValueError):
                    verify(h, c)
            loaded = verify()
            self.assertFalse(loaded["C20"].flags.writeable)
            del loaded
            with (folder / "P.npy").open("ab") as f:
                f.write(b"!")
            with self.assertRaises(ValueError):
                verify()
            (folder / "predictions.json").write_text("{}")
            with self.assertRaises(ValueError):
                verify()

    def test_order_and_view_identity(self):
        blocks = [dict(view=j, **dict.fromkeys(("E_C","E_R","E_H","E_V","M_C","M_B"),
                                               np.array([j,100+j]))) for j in range(12)]
        rows = e.error_rows("Bird", blocks, 2)
        self.assertEqual([r["M_C"] for r in rows], list(range(12))+list(range(100,112)))
        with self.assertRaises(ValueError):
            e.error_rows("Bird", blocks[::-1], 2)

    def test_stratified_weights(self):
        labels = [[0,0,1,1]]*10
        a = e.stats.bootstrap_views([4]*10, labels=labels, seed=420123)
        archived = [w[1:].copy() for w in a]
        got = e.paired_weights(labels, archived)
        for w in got:
            self.assertTrue((w[:, :2].sum(1) == 2).all())
            self.assertTrue((w[:, 2:].sum(1) == 2).all())
        archived[0][42, 0] += 1
        with self.assertRaises(ValueError):
            e.paired_weights(labels, archived)

    def test_bridge_logs(self):
        data = e.read(e.NORMAL / "bridge/calls.json")
        total = 0
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "fixture.gz"
            for group in data.values():
                for method, cell in group.items():
                    with gzip.open(path, "wt") as f:
                        for row in cell["calls"]:
                            f.write(json.dumps(row)+"\n")
                    total += ledger.audit_log(path, method, np.array(
                        [[1,1,1,1], [2,0,2,0], [0,2,0,2]]))["resample_trigger"]
                    with self.assertRaises(ValueError):
                        ledger.audit_log(path, method, np.ones((1,4), int))
            self.assertEqual(total, 20)

    def test_full_stream_synthetic_stub(self):
        w = np.ones((10001, 4), dtype=np.int64)
        w[1::2] = [2,0,2,0]
        def stub(hist, weight, device, bounds, rows, tag):
            self.assertEqual(device, "cuda")
            rows.append(dict(tag=tag, weights=weight, official30=.5, stable30=.5,
                             historical05=.2, independent=[.5,.2], trigger=False))
        with tempfile.TemporaryDirectory() as root, patch.object(ledger.stable_e0,"score",stub):
            path = Path(root)/"synthetic.gz"
            out = ledger.stream_method(path, "C20", [None]*4, None, w, lambda: None)
            self.assertFalse(out["trigger"].any())
            self.assertEqual(ledger.audit_log(path, "C20", w)["resamples"], 10000)
            with self.assertRaises(FileExistsError):
                ledger.stream_method(path, "C20", [None]*4, None, w, lambda: None)

    def test_class_integration_with_recorded_fixture(self):
        # Only stream and histogram acquisition are substituted. No GPU calls.
        from tools.attribution import e3_score as score
        fixture = e.read(e.NORMAL / "bridge/calls.json")["base"]
        x, mask = ledger.stable_e0.control()
        maps = dict.fromkeys(e.METHODS, x)
        w = np.tile([[2,0,2,0], [0,2,0,2]], (5000,1))

        def archive(path, name, h, bounds, weights, check):
            np.testing.assert_array_equal(weights[1:], w)
            np.testing.assert_array_equal(weights[0], np.ones(4))
            path.write_text("fixture only")
            vals = fixture[name]["returned"]
            idx = np.r_[0, np.tile([1,2],5000)]
            return {k:np.asarray(v)[idx] for k,v in vals.items() if k != "AP"}

        with tempfile.TemporaryDirectory() as temp, patch.object(
                score.st, "objects", return_value=np.array(fixture["A"]["hist"])), patch.object(
                score, "stream_method", archive):
            z = score.evaluate_class("Bird", maps, mask, [0,0,1,1], np.ones(4,bool),
                                     dict.fromkeys(e.METHODS, .5), w, device="cuda",
                                     ledger_dir=Path(temp))
            for k in e.METHODS:
                np.testing.assert_allclose(z["draws"][k,"AP"][:3], fixture[k]["returned"]["AP"])
                self.assertEqual(z["calls"][k]["resample_trigger"], 5000)
                self.assertEqual(z["calls"][k]["total_calls"], 10001)

    def test_population_guard(self):
        groups = []
        for j,c in enumerate(e.run.CLASSES):
            n = 69 if not j else 70
            groups.append(dict(population=dict(category=c,n=n,normal=20,abnormal=n-20,
                views=n*12,positive=8841 if not j else 8838,regions=569 if not j else 568,
                tiny=565 if j<5 else 564,fp=2,fn=10 if j<4 else 9)))
        self.assertEqual(e.validate_population(groups)["n"], 699)
        groups[3]["population"]["tiny"] -= 1
        with self.assertRaises(ValueError):
            e.validate_population(groups)
