"""Read-only version audit for TASK-019's authorized synthetic E0 revision."""
from datetime import datetime
from hashlib import sha256
import argparse
import json
from pathlib import Path
import subprocess

START = "0e4a5dfab64a002fe0b3b607e59506a643ba1092"
PARENT = "131fcf3ef11bfa496f952c6f71b05823675a2643"
CLOUD = "985f774fdb73f46a9ddf981cdefa8d5dc74e9ccd"
OLD_TREE = "7c845f9f14f750fe74a3aecac249a7f0539aced0adb24c530430663380056b09"
LEDGER = "results/complementary_phases"
REV = f"{LEDGER}/e0-revision"
CONFIG = f"{REV}/freeze-v2.json"
PROTOCOL = "instructions/TASK-019-E0-REVISION.md"
SCHEMA = "TASK019_E0_REVISION_V1"
HIST = ("freeze.json", "preflight.json", "e0.json", "e0-local.json", "audit_e0.py")
STAGES = ("fit", "calibration", "development", "test")
FIXED = ("AGENTS.md", "instructions/TASK-019.md", PROTOCOL,
         "tools/attribution/p2_metrics.py", "tools/attribution/miispr_math.py",
         "tools/environment/requirements-wsl2.lock", f"{LEDGER}/audit_e0.py")

def need(ok, message):
    if not ok:
        raise ValueError(message)

def git(*args):
    return subprocess.check_output(["git", *args], stderr=subprocess.PIPE)

def show(rev, path):
    return git("show", f"{rev}:{path}")

def lf(data):
    return sha256(data.replace(b"\r\n", b"\n")).hexdigest()

def plain(data):
    return json.loads(data)

def previous():
    return {name: show(START, f"{LEDGER}/{name}") for name in HIST}

def audit_history(get=show, invoke=git):
    b = {f: get(START, f"{LEDGER}/{f}") for f in HIST}
    freeze, cloud, reg, extra = map(plain, (b[k] for k in HIST[:4]))
    need(lf(b["freeze.json"]) == OLD_TREE and freeze["parent"] == PARENT
         and len(freeze["bindings"]) == 35, "old frozen config")
    for k,h in freeze["bindings"].items():
        need(lf(get(START,k))==h, "historic binding mismatch: "+k)
    need(invoke("rev-parse",START+"^").decode().strip()==CLOUD
        and invoke("merge-base",START,PARENT).decode().strip()==PARENT, "historic ancestry")
    need(cloud["real_status"] == "BLOCKED_RESOURCE" and cloud["normal_and_test"] == "NOT_RUN",
         "cloud receipt")
    need(reg == extra["registered"] and reg["status"] == "PASS" and reg["config"] == OLD_TREE
         and reg["head"] == CLOUD and len(reg["log_sha256"]) == 64, "registered receipt")
    need(extra["supplementary_readiness"] == "BLOCKED_IMPLEMENTATION" and extra["audit_exit"] == 1
         and extra["release_authorized"] is False and extra["scope"] == "E0_ONLY"
         and extra["audit_script_sha256"] == lf(b["audit_e0.py"])
         and extra["physical_stages"] == {s:"NOT_RUN" for s in STAGES},
         "supplementary receipt")
    return dict(start=START, parent=PARENT, old_bindings=len(freeze["bindings"]), old_config=OLD_TREE,
                cloud=cloud["real_status"], registered=reg["status"],
                supplemental=extra["supplementary_readiness"], supplemental_exit=extra["audit_exit"],
                release_authorized=False, historic_hashes={n:lf(v) for n,v in b.items()})

def binding_paths():
    return sorted(set(FIXED) | {str(p) for p in Path("tools/attribution").glob("phase_*.py")}
                             | {str(p) for p in Path("tests/attribution").glob("test_phase_*.py")})

def configuration():
    return dict(schema=SCHEMA, start=START, parent=PARENT, seed=420190, phases=list(STAGES),
                bounds=dict(free_gib=30, rss_gib=8, allocated_gib=8, output_gib=20, e0_fit_hours=4),
                release_authorized=False,
                bindings={n:lf(Path(n).read_bytes()) for n in binding_paths()})

def verify_revision(meta, receipt, *, current, commit_ref, output, config_hash, starts_at=START):
    need(meta.get("schema") == SCHEMA and meta.get("start") == starts_at
         and meta.get("release_authorized") is False, "revision config outside E0")
    need(receipt.get("producer") == commit_ref and receipt.get("base") == starts_at
         and receipt.get("config_lf_sha256") == config_hash
         and receipt.get("schema") == SCHEMA, "revision receipt is old, unbound or wrong version")
    need(receipt.get("release_authorized") is False
         and receipt.get("stages") == {s:"NOT_RUN" for s in STAGES}
         and receipt.get("private_access_count") == 0 and receipt.get("real_attempt_count") == 0,
         "private scope or release mismatch")
    need(receipt.get("inputs") == meta["bindings"] == current, "revision input hash mismatch")
    verdicts = {"BLOCKED_ASSET", "BLOCKED_RESOURCE", "BLOCKED_IMPLEMENTATION", "E0_SYNTHETIC_PASS"}
    need(receipt.get("status") in verdicts, "missing revision verdict")
    need(type(receipt.get("audit_exit")) is int and receipt["audit_exit"] ==
         (0 if receipt["status"] == "E0_SYNTHETIC_PASS" else 1), "revision exit code contradicts verdict")
    metrics=receipt.get("metric_library_status")
    need(metrics in verdicts and (receipt["status"]!="E0_SYNTHETIC_PASS" or metrics=="E0_SYNTHETIC_PASS"),
         "producer claims pass without matching metric result")
    time = datetime.fromisoformat(receipt["finished_utc"])
    need(time.tzinfo is not None and receipt["outputs"] and receipt["outputs"]==output,
         "invalid time or revision output hash mismatch")
    return dict(current=receipt["status"], launch_eligible=False, release_authorized=False,
                producer=commit_ref, revision_bindings=len(current))

def audit():
    out=audit_history()
    # Historical receipts remain the identical bytes under LF normalization on current branch.
    for name in HIST[:4]:
        need(lf(Path(f"{LEDGER}/{name}").read_bytes()) == out["historic_hashes"][name],
             "historical receipt changed: "+name)
    cfg=Path(CONFIG)
    need(cfg.is_file(), "revision configuration missing")
    meta=plain(cfg.read_bytes())
    need(meta==configuration(), "revision configuration describes different files")
    rpath=Path(f"{REV}/receipt.json")
    need(rpath.is_file(), "revision receipt missing; release remains false")
    r=plain(rpath.read_bytes())
    producer=r["producer"]
    head=git("rev-parse","HEAD").decode().strip()
    need(git("merge-base",producer,head).decode().strip()==producer and
         git("rev-parse",producer+"^").decode().strip()==START and
         lf(show(producer,CONFIG))==lf(cfg.read_bytes()), "producer ancestry or frozen config")
    for n,h in meta["bindings"].items():
        need(lf(show(producer,n))==h,"producer input mismatch: "+n)
    names=r.get("outputs",{})
    need(set(names)=={"validation.json","metrics.json"}, "incomplete output receipt")
    output={n:lf((rpath.parent/n).read_bytes()) for n in names}
    m=plain((rpath.parent/"metrics.json").read_bytes())
    v=plain((rpath.parent/"validation.json").read_bytes())
    need(m["status"]==r["metric_library_status"] and v["producer"]==producer
         and v["synthetic_exit"] in (0,1) and v["metrics_exit"] ==
              (0 if m["status"]=="E0_SYNTHETIC_PASS" else 1)
         and m["release_authorized"] is False
         and {(a["side"],a["fixture"],a["device"]) for a in m["cases"]} ==
              {(n,k,d) for n in (16,224) for k in ("ramp","strong") for d in ("cpu","cuda")}
         and len(m["cases"])==8, "evidence and receipt disagree")
    need(v["synthetic_exit"]==0 or r["status"]=="BLOCKED_IMPLEMENTATION", "suite failed")
    out.update(verify_revision(meta,r,current=configuration()["bindings"],commit_ref=producer,
                               output=output, config_hash=lf(cfg.read_bytes())))
    return out

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=["history","freeze","audit"])
    a=p.parse_args()
    if a.command=="freeze":
        target=Path(CONFIG)
        need(not target.exists(), "refusing to overwrite frozen revision")
        target.write_text(json.dumps(configuration(),sort_keys=True,indent=2)+"\n",encoding="utf-8")
    else:
        print(json.dumps(audit_history() if a.command=="history" else audit(),
                         indent=2,sort_keys=True,allow_nan=False))

if __name__=="__main__":
    main()
