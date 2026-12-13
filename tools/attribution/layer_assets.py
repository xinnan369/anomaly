"""TASK-010C byte-only preflight. Do not map cache values or open score arrays."""

import hashlib
import shutil
import time
from pathlib import Path
import psutil
from tools.attribution import st_nrc_run as n, raw_t2 as t
from tools.attribution.vicr_inventory import header
from tools.comprehensive.offline import enable_offline

ROOT = Path("E:/date/task-010c")
CACHE = Path("D:/vicad-syn/task-004")
MAN = Path("D:/vicad-syn/task-002-stage2/dataset/jsons/meta_unsupervised.json")
R = Path("results/layer_matching")
S = Path("results/st_nrc_real_defect")
check = t.require


class Guard:
    def __init__(self, limit):
        self.limit = limit
        self.proc = psutil.Process()
        self.start = time.monotonic()
        self.before = self.proc.io_counters()
        self.low = 2**60
        self.calls = 0
        self.check(True)

    def check(self, refresh=False):
        self.calls += 1
        if refresh:
            self.used = sum(
                p.stat().st_size for d in (ROOT, R) for p in d.rglob("*") if p.is_file()
            )
        self.low = min(shutil.disk_usage(ROOT).free, self.low)
        self.peak = self.proc.memory_info().peak_wset
        self.sec = time.monotonic() - self.start
        check(
            self.sec < self.limit
            and self.used < 20 * 2**30
            and self.low >= 10 * 2**30
            and self.peak < 8 * 2**30,
            "BLOCKED_RESOURCE",
        )

    def report(self):
        self.check(True)
        io = self.proc.io_counters()
        return dict(
            seconds=self.sec,
            peak=self.peak,
            low=self.low,
            bytes=self.used,
            checks=self.calls,
            read=io.read_bytes - self.before.read_bytes,
            write=io.write_bytes - self.before.write_bytes,
            gpu=None,
        )


def main():
    enable_offline()
    root = ROOT / "audit1"
    root.mkdir(parents=True)
    g = Guard(7200)
    try:
        check(t.sha(MAN) == n.MANIFEST_SHA, "manifest")
        freeze = CACHE / "run-v2/freeze.json"
        check(
            t.sha(freeze) == t.read(n.CONFIG)["bindings"]["upstream_freeze"], "freeze"
        )
        inventory = t.records(n.INVENTORY)
        prior = t.read(S / "assets.json")["caches"]
        check(len(inventory) == len(prior) == 20, "inventory")
        rows = []
        for r, old in zip(inventory, prior, strict=True):
            g.check(True)
            folder = CACHE / r["registered_path"]
            p = folder / "features.npy"
            meta = folder / "features.json"
            check(t.sha(meta) == r["metadata_sha256"], "metadata")
            info = t.read(meta)
            b = info["binding"]
            with p.open("rb") as f:
                hdr, offset = header(f)
            shape = (int(r["objects"]) * 120, 3, 256, 768)
            check(
                hdr == {"descr": "<f2", "fortran_order": False, "shape": shape}
                and b["layers"] == [4, 8, 12]
                and b["shape"] == list(shape)
                and b["order_sha256"] == r["order_sha256"]
                and b["dtype"] == "float16"
                and info["position"] == shape[0]
                and info["status"] == "PASS"
                and b["source"]
                == dict(
                    revision=r["release"],
                    weights=r["weight_historical_sha256"],
                    encoder=r["encoder_sha256"],
                )
                and t.read(freeze)["git_sha"] == r["run_seal_commit"],
                "header",
            )
            stat = p.stat()
            check(
                stat.st_size
                == int(r["file_bytes"])
                == info["bytes"]
                == offset + shape[0] * 3 * 256 * 768 * 2,
                "length",
            )
            start = time.monotonic()
            h = hashlib.sha256()
            with p.open("rb") as f:
                while data := f.read(8 * 1024**2):
                    h.update(data)
            check(
                all(old[k] == v for k, v in r.items())
                and h.hexdigest()
                == old["actual_sha256"]
                == r["array_historical_sha256"]
                == info["sha256"]
                and stat.st_mtime_ns == p.stat().st_mtime_ns,
                str(p),
            )
            rows.append(
                dict(
                    **r,
                    mtime=stat.st_mtime_ns,
                    verified=h.hexdigest(),
                    seconds=time.monotonic() - start,
                )
            )
            print(r["category"], r["split"], rows[-1]["seconds"], flush=True)
            g.check(True)
        files = {}
        for k, v in t.read(S / "external-hashes.json").items():
            if (
                k.endswith("-targets.npz")
                or k.startswith("scores/")
                and k.endswith((".json", ".npz"))
            ):
                p = Path("E:/date/task-008c3-st-nrc") / k
                check(t.sha(p) == v["sha256"] and p.stat().st_size == v["size"], k)
                files[k] = v
        check(len(files) == 250, "test archive count")
        for c, roles in t.read(t.FOLDS)["folds"].items():
            for role in t.ROLES:
                p, _ = t.verify_archive(role, c, roles[role])
                files[p.name] = dict(size=p.stat().st_size, sha256=t.sha(p))
        n.write(
            root / "audit.json", dict(caches=rows, files=files, resource=g.report())
        )
        print(g.report())
    except Exception as e:
        n.write(root / "failure.json", dict(error=repr(e), seconds=g.sec))
        raise


if __name__ == "__main__":
    main()
