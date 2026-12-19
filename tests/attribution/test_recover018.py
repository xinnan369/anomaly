"""Recovery preflight: no private inputs or network."""

from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import tempfile, os, unittest, json
import numpy as np
import torch
from tools.attribution import recover018 as r
from tools.attribution.resolution import save, read, table, textsha
import test_context_matching as original_tests


class Recovery(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(420180)
        torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32 = False
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.out = Path(os.getenv("R018_TABLES", str(self.root)))

    def test_cuda(self):
        logs = defaultdict(list)
        groups = r.validate_groups(
            read(r.H / "Bird-design.json")[0]["design"],
            r.rows(r.H / "assignments.csv"),
            "Bird",
            0,
        )
        refs = list(map(str, range(18)))
        for s, lamps in enumerate(groups):
            dx, dy = r.mm.PHASES[s]
            shape = (len(lamps), 32 - dy, 32 - dx, 768)
            base = torch.randn(*shape, device="cuda")
            b = torch.empty((18, *shape), dtype=torch.float16, device="cuda")
            for v in b:
                v.copy_(r.unit(base + 0.18 * torch.randn_like(base)))
            b[2, :, 0, 0] = b[1, :, 0, 0]
            b[0, :, 0, 0] = b[1, :, 0, 0]
            for fit, q in [(True, b), (False, b[:3])]:
                ids = refs if fit else ["u", "v", "w"]
                tag = dict(
                    phase=s,
                    role="fit" if fit else "pair+tail",
                    original_lamps=" ".join(map(str, lamps + 1)),
                )
                values, diff = r.phase(
                    q,
                    b,
                    0.007,
                    lamps,
                    fit,
                    ids,
                    refs,
                    self.root,
                    tag,
                    defaultdict(float),
                    logs,
                    True,
                )
                assert diff <= 2e-6 and values["m"].shape == q.shape[:-1]
            del b, q, base
        assert len(logs["batch"]) == 4 and len(logs["regression"]) == 8
        for key in ["batch", "regression"]:
            table(self.out / f"virtual-{key}.csv", logs[key])
        table(
            self.out / "virtual-diagonal.csv",
            [
                {
                    k: v
                    for k, v in z.items()
                    if k in ("phase", "role", "n", "diagonal_equal", "choice_changes")
                }
                for z in logs["regression"]
            ],
        )
        (self.out / "virtual-events.jsonl").write_bytes(
            (self.root / "events.jsonl").read_bytes()
        )
        print(
            "batch diagnostics",
            [(v["maximum"], v["over"], v["changes"]) for v in logs["batch"]],
        )

    def test_failures(self):
        refs = list(map(str, range(18)))
        b = torch.rand(18, 3, 4, 4, 768, device="cuda", dtype=torch.float16)
        for reason in ("over", "nan", "identity", "lamp", "hash"):
            root = self.root / reason
            root.mkdir()
            folder = root / "fit"
            event = dict(stage="fit", head="virtual")
            r.attempt(folder, event)
            with self.assertRaises(FileExistsError):
                r.attempt(folder, event)
            g = SimpleNamespace(
                probe=defaultdict(list), completed=[], test_access=False
            )
            g.probe["assets"].append(dict(role="synthetic"))

            def inject(*args):
                out = original(*args)
                if reason == "over":
                    out[0][0, 0, 0, 0] += 0.001
                return out

            original = r.prev.match
            try:
                if reason == "lamp":
                    seq = r.rows(r.H / "assignments.csv")
                    seq[0]["lamps"] = "01 01 01"
                    r.validate_groups(
                        read(r.H / "Bird-design.json")[0]["design"], seq, "Bird", 0
                    )
                if reason == "hash":
                    r.f.verified(
                        folder,
                        Path("attempt.json"),
                        dict(
                            size=(folder / "attempt.json").stat().st_size, sha256="bad"
                        ),
                        {},
                    )
                q = b.clone()
                if reason == "nan":
                    q[0, 0, 0, 0, 0] = torch.nan
                with patch.object(r.prev, "match", side_effect=inject):
                    r.phase(
                        q,
                        b,
                        0.007,
                        np.arange(3),
                        True,
                        refs[::-1] if reason == "identity" else refs,
                        refs,
                        folder,
                        dict(phase=1),
                        defaultdict(float),
                        g.probe,
                    )
            except ValueError as ex:
                r.fail(root, folder, event, g, {}, ex, str(ex))
            else:
                self.fail(reason)
            assert (
                read(folder / "exit.json")["exit"] == 1
                and (folder / "probe-assets.csv").exists()
            )
            assert not (root / "fit-seal.json").exists()
            with self.assertRaises(FileNotFoundError):
                r.previous(root, root, "fit", "virtual")
            if reason in ("over", "nan"):
                last = json.loads(
                    (folder / "events.jsonl").read_text().splitlines()[-1]
                )
                assert last.get("first") or last["event"] == "nonfinite"

    def test_sequence(self):
        root = self.root / "receipts"
        root.mkdir()
        save(root / "freeze.json", {})
        for s in ("fit", "calibration", "development", "test"):
            folder = self.root / s
            r.attempt(folder, dict(stage=s))
            logs = defaultdict(list)
            blocks = {}
            total = {}
            status = "PASS"
            if s in ("development", "test"):
                for i, c in enumerate(sorted(read(r.f.fa.FOLDS)["folds"])):
                    original_tests.Checks().virtual(
                        c,
                        i,
                        s,
                        root,
                        logs,
                        blocks,
                        SimpleNamespace(
                            device=torch.device("cuda:0"), check=lambda *args: None
                        ),
                    )
                logs["effects"] = r.st.effects(blocks)
                total = r.st.totals(logs["area"], logs["bands"])
                status = (
                    r.ev.decision(blocks, logs, total)
                    if s == "test"
                    else r.st.dev(total, 1)
                )
            path = root / (s + "-seal.json")
            save(
                path,
                dict(
                    head="virtual",
                    status=status,
                    summary=total,
                    max_g=1,
                    outputs=r.dump(root, s, logs),
                    config=textsha(root / "freeze.json"),
                    external={},
                ),
            )
            end = dict(exit=0, seal=textsha(path))
            save(folder / "exit.json", end)
            save(root / (s + "-exit.json"), end)
            r.st.audit(s, root)
            if s != "test":
                r.previous(root, self.root, s, "virtual")
            else:
                with self.assertRaises(ValueError):
                    r.previous(root, self.root, s, "virtual")
