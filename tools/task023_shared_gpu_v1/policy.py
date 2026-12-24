"""Auditable resource policy for the seen stage only; never queries other processes or identities."""
import subprocess
import time
from pathlib import Path
from tools.task023 import common as c
from tools.task023 import engine
from tools.task023.experiment import Session

BASE = "37173f5525f5bb9803bf1966cf1b1c9630539337"
POLICY = "task023-shared-gpu-v1"
FLOOR_MIB = 4096
QUERY = ["nvidia-smi", "--query-gpu=index,memory.total,memory.free,utilization.gpu",
         "--format=csv,noheader,nounits"]
ROOT = Path(__file__).resolve().parents[2]
FOLDER = Path(__file__).resolve().parent
MANIFEST = ROOT / "results/backbones_baselines/shared-gpu-v1/binding.json"
FILES = {"__init__.py", "policy.py", "predict.py"}

def verify_bundle(expected):
    """Expected digest comes from the independently pinned launch configuration."""
    c.require(c.safehex(expected) and c.sha(MANIFEST) == expected, "amendment digest")
    b = c.load(MANIFEST)
    c.require(set(b) == {"schema","scientific_producer_commit_sha","frozen_predict_sha256",
                         "frozen_session_sha256","module_sha256","headroom_MiB","timing_claim"} and
              b["schema"] == POLICY and b["scientific_producer_commit_sha"] == BASE and
              b["headroom_MiB"] == FLOOR_MIB and b["timing_claim"] is False,
              "amendment manifest does not match policy")
    c.require(b["frozen_predict_sha256"] == c.sha(ROOT / "tools/task023/predict.py") and
              b["frozen_session_sha256"] == c.sha(ROOT / "tools/task023/experiment.py") and
              c.frozen_source() == BASE, "historical science binding")
    c.require(set(b["module_sha256"]) == FILES and
              set(x.name for x in FOLDER.iterdir()) == FILES, "unexpected amendment module")
    for n in sorted(FILES):
        p = FOLDER/n
        c.require(p.is_file() and not p.is_symlink() and c.sha(p) == b["module_sha256"][n],
                  "amendment module changed: "+n)
    return expected

def parse_snapshot(raw, require_headroom=True):
    """Exactly one visible device, exact integer MiB units, no PID or process listing."""
    rows = [v.strip() for v in raw.splitlines() if v.strip()]
    if len(rows) != 1:
        raise ValueError("expected exactly one local GPU telemetry row")
    cols = [x.strip() for x in rows[0].split(",")]
    if len(cols)!=4 or any(not (x.isascii() and x.isdigit()) for x in cols):
        raise ValueError("GPU telemetry unavailable or not numeric")
    idx,total,free,util=map(int,cols)
    if idx!=0 or total<=0 or not (0<=free<=total and 0<=util<=100):
        raise ValueError("invalid GPU telemetry")
    if require_headroom and free<FLOOR_MIB:
        raise ValueError("BLOCKED_GPU_HEADROOM: need at least 4096 MiB free")
    return dict(index=idx,total_MiB=total,free_MiB=free,utilization_percent=util)

def snapshot(require_headroom=True):
    try:
        x=subprocess.run(QUERY,check=True,text=True,capture_output=True,timeout=10)
    except (OSError,ValueError,subprocess.SubprocessError) as err:
        raise ValueError("BLOCKED_GPU_RESOURCE_TELEMETRY") from err
    return parse_snapshot(x.stdout,require_headroom)

class SharedSeenSession(Session):
    """Original model loading, features, maps, state, and all normal-stage guards are inherited."""
    def net(self):
        c.require(self.role=="seen-rgb","shared GPU policy only approved for seen prediction")
        self._start=snapshot()
        self._last=time.monotonic()
        self._polls=1
        self._failed=0
        self._least=self._start["free_MiB"]
        self._most=self._start["utilization_percent"]
        return engine.model(self.model_source,self.weight)

    def guard(self):
        # Keep existing disk/RAM/time/OOM behaviour. Mid-run counters are observational;
        # missing telemetry or other resource contention never authorizes a repeat.
        super().guard()
        now=time.monotonic()
        if hasattr(self,"_last") and now-self._last>=60:
            self._last=now
            try: x=snapshot(False)
            except ValueError:
                self._failed+=1
            else:
                self._polls+=1
                self._least=min(self._least,x["free_MiB"])
                self._most=max(self._most,x["utilization_percent"])

    def resource(self):
        out=super().resource()
        if hasattr(self,"_start"):
            out["shared_gpu"]=dict(policy=POLICY,start=self._start,samples=self._polls,
                    missing_samples=self._failed,min_free_MiB=self._least,
                    max_utilization_percent=self._most,exclusive_timing_claim=False)
        return out
