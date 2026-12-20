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
V3_BASE = "b494ca3730c9c03cd1f17771f4f9d67391411704"
PRIOR = "f2a89be84040fe33d117ee6e7dd4d0038d6b29e3"
PREV_CONFIG = "02ba97083bf908a977d4349635eb9898853be69758b7c96cece928fd56b7ea69"
ROUND = "1871da9d0daf3b8e5953483f26e48d0702267868"
REV = f"{LEDGER}/e0-interface-v4"
CONFIG = f"{REV}/freeze-v4.json"
PROTOCOL = "instructions/TASK-019-E0-REVISION.md"
SCHEMA = "TASK019_E0_INTERFACE_V4"
HIST = ("freeze.json", "preflight.json", "e0.json", "e0-local.json", "audit_e0.py")
STAGES = ("fit", "calibration", "development", "test")
FIXED = ("AGENTS.md", "instructions/TASK-019-E0-INTERFACE.md",
         f"{LEDGER}/e0-official-v3/metrics.json", f"{LEDGER}/e0-audit/freeze-v3.json", "instructions/TASK-019.md", PROTOCOL, "instructions/TASK-019-E0-AUDIT.md",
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
    previous=f"{LEDGER}/e0-revision/"
    raw=get(V3_BASE,previous+"freeze-v2.json")
    cfg=plain(raw)
    need(lf(raw)==PREV_CONFIG and len(cfg["bindings"])==23,"prior configuration")
    need(invoke("rev-parse",V3_BASE+"^").decode().strip()==PRIOR
         and invoke("rev-parse",PRIOR+"^").decode().strip()==START,"prior ancestry")
    for name,digest in cfg["bindings"].items():
        need(lf(get(PRIOR,name))==digest,"prior binding "+name)
    for name in ("freeze-v2.json","metrics.json","validation.json","receipt.json"):
        path=previous+name
        need(lf(get(V3_BASE,path))==lf(Path(path).read_bytes()),"prior artifact "+name)
    v3 = "6b704cff22da003b58e1acd49a4b80a5e19cdf50"
    need(invoke("rev-parse",ROUND+"^^").decode().strip()==v3
         and invoke("rev-parse",v3+"^").decode().strip()==V3_BASE,"v3 ancestry")
    path = f"{LEDGER}/e0-audit/freeze-v3.json"
    raw = get(v3,path)
    need(lf(raw)==lf(Path(path).read_bytes())=="be3de5d83eeeaf6d0985522b6dd908c59faaa25ab23a6d1071f1cec710356269","v3 freeze")
    bindings = plain(raw)["bindings"]
    need(len(bindings)==27 and all(lf(get(v3,n))==h for n,h in bindings.items()),"v3 bindings")
    for folder in ("e0-audit","e0-official-v3"):
        for key in ("metrics","receipt","validation"):
            name=f"{LEDGER}/{folder}/{key}.json"
            need(lf(get(ROUND,name))==lf(Path(name).read_bytes()),"v3 output "+name)
    return dict(v3_bindings=27,previous_bindings=23,start=START, parent=PARENT, old_bindings=len(freeze["bindings"]), old_config=OLD_TREE,
                cloud=cloud["real_status"], registered=reg["status"],
                supplemental=extra["supplementary_readiness"], supplemental_exit=extra["audit_exit"],
                release_authorized=False, historic_hashes={n:lf(v) for n,v in b.items()})

def binding_paths():
    return sorted(set(FIXED) | {p.as_posix() for p in Path("tools/attribution").glob("phase_*.py")}
                             | {p.as_posix() for p in Path("tests/attribution").glob("test_phase_*.py")})

def configuration():
    return dict(schema=SCHEMA, start=ROUND, parent=PARENT, previous_config=lf(Path(LEDGER,'e0-audit','freeze-v3.json').read_bytes()), seed=420190, phases=list(STAGES),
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
         git("rev-parse",producer+"^").decode().strip()==ROUND and
         lf(show(producer,CONFIG))==lf(cfg.read_bytes()), "producer ancestry or frozen config")
    for n,h in meta["bindings"].items():
        need(lf(show(producer,n))==h,"producer input mismatch: "+n)
    names=r.get("outputs",{})
    need(set(names)=={"validation.json","metrics.json"}, "incomplete output receipt")
    output={n:lf((rpath.parent/n).read_bytes()) for n in names}
    m=plain((rpath.parent/"metrics.json").read_bytes())
    v=plain((rpath.parent/"validation.json").read_bytes())
    from .phase_evidence import validate
    need("tests" in v,"missing test ledger")
    status=validate(m,v)
    from .phase_interface import verify
    out['paths']=verify(m,v)
    need(status==r["status"] and m["status"]==r["metric_library_status"]
         and v["producer"]==producer,"evidence and receipt disagree")
    out.update(verify_revision(meta,r,current=configuration()["bindings"],commit_ref=producer,
                               output=output, config_hash=lf(cfg.read_bytes()),starts_at=ROUND))
    return out

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=["history","freeze","audit"])
    a=p.parse_args()
    if a.command=="freeze":
        target=Path(CONFIG)
        need(not target.exists(), "refusing to overwrite frozen revision")
        target.parent.mkdir(exist_ok=True)
        target.write_text(json.dumps(configuration(),sort_keys=True,indent=2)+"\n",encoding="utf-8")
    else:
        print(json.dumps(audit_history() if a.command=="history" else audit(),
                         indent=2,sort_keys=True,allow_nan=False))

if __name__=="__main__":
    main()
