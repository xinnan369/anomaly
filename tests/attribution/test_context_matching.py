"""E0 uses no private data. Include the CUDA fixture via TASK018_CUDA=1."""

import hashlib, os, tempfile, unittest
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import torch
from tools.attribution import (
    context_matching as run,
    context_evaluation as f,
    context_math as m,
    context_stats as st,
)
from tools.attribution.context_engine import validate_groups, id_check, metric
from tools.attribution.resolution import read, rows, save
from tools.attribution import miispr_math as mm


class Checks(unittest.TestCase):
    def test_oracle(self):
        torch.set_num_threads(1)
        rng = np.random.default_rng(420180)
        worst = 0
        for case in range(300):
            l = [3, 4, 10][case % 3]
            h, w = rng.integers(4, 7, size=2).tolist()
            r = 17 + case % 2
            a = rng.random((l, h, w, r, 25), dtype=np.float32)
            if not case % 13:
                a.fill(0.25)
            d = torch.from_numpy(a)
            D, C, L, Z, valid, num = m.costs(d, 0.125)
            actual = m.reduce_one(d, 0.125)
            for y, x in np.ndindex(h, w):
                js = []
                means = []
                for j, (dy, dx) in enumerate(m.OFF):
                    if not (0 <= y + dy < h and 0 <= x + dx < w):
                        continue
                    loc = [
                        (i, k)
                        for i in range(y - 1, y + 2)
                        for k in range(x - 1, x + 2)
                        if (i, k) != (y, x)
                        and 0 <= i < h
                        and 0 <= k < w
                        and 0 <= i + dy < h
                        and 0 <= k + dx < w
                    ]
                    assert len(loc) == num[0, y, x, 0, j].item() > 0
                    js.append(j)
                    means.append(
                        np.mean([a[:, i, k, :, j] for i, k in loc], axis=0, dtype=float)
                    )
                mean = np.stack(means, -1)
                other = np.stack([np.delete(mean, t, axis=0).mean(0) for t in range(l)])
                base = a[:, y, x][:, :, js]
                center = np.stack(
                    [np.delete(base, t, axis=0).mean(0, dtype=float) for t in range(l)]
                )
                penalty = np.array(
                    [sum(i * i for i in m.OFF[j]) / 32 for j in js], np.float32
                )
                cost = (base + penalty).astype(float)
                hard = np.argmin(other.reshape(l, -1), axis=1)
                hardcost = cost.reshape(l, -1)[np.arange(l), hard]
                low = cost.min((1, 2))
                assert np.array_equal(hardcost, actual["H"][:, y, x].numpy())
                for k, u in zip("XLZU", [other, mean, center, np.roll(other, -1, 1)]):
                    score = (cost + u).min((1, 2)) - u.min((1, 2))
                    assert np.max(abs(score - actual[k][:, y, x].numpy())) < 2e-6
                    if k == "X":
                        worst = max(
                            worst,
                            np.max(abs(score - low - actual["g"][:, y, x].numpy())),
                        )
                        assert np.max(abs(other - C[:, y, x].numpy()[:, :, js])) < 1e-10
            k = rng.permutation(r)
            copy = m.reduce_one(d[:, :, :, k], 0.125)
            assert torch.equal(copy["X"], actual["X"])
        print("300 grids max error", worst)
        assert worst <= 1e-10

    def test_properties(self):
        gen = torch.Generator().manual_seed(420180)
        a = torch.rand(3, 5, 4, 18, 25, generator=gen)
        b = a.clone()
        b[0] += 1
        b[:, 1, 1] += 2
        assert (
            m.costs(a, 0)[1][0, 1, 1] - m.costs(b, 0)[1][0, 1, 1]
        ).abs().max() < 1e-10
        assert torch.equal(m.eligible(a, 2)[:, :, :, 2], a[:, :, :, 3])
        v = torch.tensor([[0.1, 0.4, 0.9]], dtype=torch.float64)
        c = torch.tensor([[0.5, 0.1, 0]], dtype=torch.float64)
        for offset in (0, 8):
            gap, chosen, hard = m.conflict(v - v.min(), c + offset, v > 0)
            assert abs(0.1 + gap - 0.5) < 1e-10 and hard == 2 and chosen == 1
        for bad in [a * torch.nan, -a, a[:1], a[:, :, :3]]:
            with self.assertRaises(ValueError):
                m.costs(bad, 0.1)
        for l in (3, 4, 10):
            q = torch.rand(18, l, 5, 4, 13, generator=gen)
            x = m.distances(q[:2], q)
            for j, (dy, dx) in enumerate(m.OFF):
                assert torch.allclose(
                    x[:, :, 2, 1 if dx >= 0 else 2, :, j],
                    (
                        2
                        - 2
                        * torch.einsum(
                            "nld,rld->nlr",
                            q[:2, :, 2, 1 if dx >= 0 else 2],
                            q[:, :, 2 + dy, (1 if dx >= 0 else 2) + dx],
                        )
                    ).clamp_min(0),
                    atol=2e-6,
                )

    def test_binding(self):
        assigned = rows(f.H / "assignments.csv")
        for c in sorted(read(run.f.fa.FOLDS)["folds"]):
            for j, v in enumerate(read(f.H / f"{c}-design.json")):
                validate_groups(v["design"], assigned, c, j)
        assigned[0]["lamps"] = "01 01 01"
        with self.assertRaises(ValueError):
            validate_groups(
                read(f.H / "Bird-design.json")[0]["design"], assigned, "Bird", 0
            )
        with self.assertRaises(ValueError):
            id_check(["b", "a"], hashlib.sha256(b"a\nb").hexdigest())
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "a").write_bytes(b"x")
            with self.assertRaises(ValueError):
                run.f.verified(path, Path("a"), dict(size=1, sha256="bad"), {})
            with self.assertRaises(FileExistsError):
                save(path / "a", {})
        st.previous()

    def test_mapping(self):
        rng = np.random.default_rng(420180)
        groups = mm.groups(rng.permutation(10))
        parts = [
            rng.random((2, 10, 32 - y, 32 - x), dtype=np.float32) for x, y in mm.PHASES
        ]
        a, b = m.readout(
            [parts[0]] + [z[:, g] for z, g in zip(parts[1:], groups)], groups
        )
        np.testing.assert_array_equal(
            b, mm.pixels(m.average(parts[0].mean(1), parts[1:], groups).reshape(2, -1))
        )
        x = np.tile(a[:, None], (1, 12, 1, 1))
        y = np.tile(b[:, None], (1, 12, 1, 1))
        x[:, 0] = 0
        z = m.assign(x, y)
        assert np.array_equal(z, m.assign(x, y + 0))
        for t in (-1, 0, 0.4, 2):
            assert np.array_equal((x > t).sum((1, 2, 3)), (z > t).sum((1, 2, 3)))
        assert np.any(z[:, 0] > 0)
        assert np.array_equal(m.assign(x, np.ones_like(x)), x)
        assert st.dev({"X_domains": 11, "P_domains": 10}, 0) == "STOP_NO_CONTEXT_SIGNAL"
        assert st.dev({"X_domains": 12, "P_domains": 10}, 1) == "STOP_DEV_FRAGMENTATION"

    @unittest.skipUnless(os.getenv("TASK018_CUDA"), "CUDA fixture")
    def test_virtual(self):
        g = SimpleNamespace(device=torch.device("cuda:0"), check=lambda *args: None)
        torch.cuda.set_device(g.device)
        torch.manual_seed(420180)
        torch.backends.cuda.matmul.allow_tf32 = False
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            save(root / "freeze.json", {})
            for stage in ["development", "test"]:
                logs = defaultdict(list)
                blocks = {}
                for i, c in enumerate(sorted(read(run.f.fa.FOLDS)["folds"])):
                    self.virtual(c, i, stage, root, logs, blocks, g)
                logs["effects"] = st.effects(blocks)
                total = st.totals(logs["area"], logs["bands"])
                status = (
                    f.decision(blocks, logs, total)
                    if stage == "test"
                    else st.dev(total, 1)
                )
                save(
                    root / (stage + "-seal.json"),
                    dict(
                        status=status,
                        config=st.digest(root / "freeze.json"),
                        outputs=run.dump(root, stage, logs),
                        max_g=1,
                        summary=total,
                    ),
                )
                st.audit(stage, root)
                (root / (stage + "-area-Bird.csv")).write_bytes(b"bad")
                with self.assertRaises(AssertionError):
                    st.audit(stage, root)

    def virtual(self, c, i, stage, root, logs, blocks, g):
        lamps = [3, 4, 10][i % 3]
        ref = torch.rand((18, lamps, 5, 6, 32), device=g.device).half()
        out = metric(ref[:2], ref, 0.125, 0, 0, True, defaultdict(float), None)
        gold = run.engine.prev.match(
            run.engine.unit(ref), run.engine.unit(ref), 0.125, True
        )[0]
        assert abs(out["m"] - gold[:2]).max() <= 2e-6
        ids = ["synthetic0", "synthetic1"]
        x = np.zeros((2, 12, 224, 224), np.float32)
        x[1, 0, 100, 100] = 1
        data = {k: x.copy() for k in f.METHODS}
        m = x > 0
        y = np.array([0, 1])
        for k in run.engine.DIAG:
            data[k] = np.zeros_like(x)
        w = f.p2.bootstrap_weights(y, f.rng(420123, i), 10000)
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

        target = root / "virtual.npz"
        np.savez(target, objects=ids, masks=m, labels=y, metadata=m.any((2, 3)))
        if stage == "development":
            w = f.rng(420122, i).multinomial(2, [0.5, 0.5], 10000)
        with patch.object(f, "read", side_effect=read), patch.object(
            f, "rows", side_effect=rows
        ):
            run.evaluate(
                c,
                i,
                stage,
                ids,
                data,
                np.zeros_like(x),
                target,
                w,
                dict(A=0.5, B=0.5),
                logs,
                g,
                blocks,
            )
        if stage == "test":
            for k in f.METHODS:
                for key in ("AP", "pro30", "pro05"):
                    np.testing.assert_allclose(blocks[c][k, key], 1)

    @unittest.skipUnless(os.getenv("TASK018_CUDA"), "CUDA fixture")
    def test_full_phase(self):
        e = run.engine
        torch.manual_seed(420180)
        torch.backends.cuda.matmul.allow_tf32 = False
        groups = [np.arange(10), *mm.groups(np.array([6, 3, 7, 2, 5, 0, 8, 1, 4, 9]))]
        banks = []
        lamps = []
        for s, (dx, dy) in enumerate(mm.PHASES):
            b = torch.rand(18, 10, 32 - dy, 32 - dx, 32, device="cuda").half()
            banks.append(b[:, groups[s]].contiguous())
            lamps.append(e.prev.match(e.unit(b), e.unit(b), 0.125, True)[0])
        a = lamps[0].mean(1)
        raw = dict(
            A=a.reshape(18, 1, -1),
            B=m.average(a, lamps[1:], groups[1:]).reshape(18, 1, -1),
        )
        plan = dict(
            bank=[dict(gamma=0.125)] * 4,
            high=float(np.quantile(lamps[0], 0.99, method="higher")),
        )
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "lights.npz"
            np.savez(p, **{str(j): v for j, v in enumerate(lamps + [lamps[0]])})
            with patch.object(run.f, "source", return_value=p):
                logs = defaultdict(list)
                out, h, peak, cost = e.process(
                    "Bird",
                    0,
                    None,
                    banks,
                    None,
                    plan,
                    groups,
                    "fit",
                    raw,
                    {},
                    logs,
                    SimpleNamespace(check=lambda: None),
                    list(range(18)),
                )
                assert h.shape == out["g"].shape == (18, 224, 224) and peak > 0
                assert len(logs["error"]) == 4 and len(logs["support"]) == 8
                print("phase replay", logs["replay"])
