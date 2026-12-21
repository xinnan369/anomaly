"""Read-only verifier specifically for the E0 official v3 blocked observation."""
from pathlib import Path
import hashlib
import json
import math
import sys
import numpy as np

sys.path.insert(0, str(Path.cwd()))
from tools.attribution import phase_revision as rev, phase_evidence as ev

here = Path(__file__).resolve().parent
producer = "6b704cff22da003b58e1acd49a4b80a5e19cdf50"
start = "781c28e5e4c1559d677b2af383c822bdd3bb2ec0"
need = rev.need


def cell(c, versions):
    side, name, device = (c[k] for k in ("side", "fixture", "device"))
    x = np.arange(24 * side**2, dtype=np.float32).reshape(2,12,side,side)
    x /= np.float32(x.size)
    mask = np.zeros_like(x, dtype=bool)
    mask[1,4,3:9,2:7] = True
    if name == "strong":
        x += np.float32(.35)*mask
    for a, key in ((x,"x_hash"), (mask,"m_hash")):
        need(hashlib.sha256(a.tobytes()).hexdigest() == c[key], key)
    o, r = c["original"], c["revision"]
    cpu = device == "cpu"
    need(c["boxes"] == r["boxes"] == 50 and r["device"] == device
         and o["dtype"] == "torch.float32" and r["mask_dtype"] == "torch.uint8"
         and r["score_dtype"] == "float32"
         and r["dtype"] == ("torch.float64" if cpu else "torch.float32")
         and all(r[k] == versions[k] for k in ("torch","adeval")), "execution metadata")
    need(not set(r).intersection(("0.3","0.05","official_30_abs_difference","draw_count",
                                  "draws","prediction_seal","seal_after")), "unexpected downstream evidence")
    if cpu:
        need(all(z["exception"] == "RuntimeError" and "official_30" not in z
                 and "official_30_finite" not in z for z in (o,r))
             and "input float and hist double" in o["reason"]
             and "cuda:0 and cpu" in r["reason"]
             and not {"positive","negative"}.intersection(r), "CPU first error")
        original = "FAIL"
    else:
        raw = o["official_30"]
        finite = ev.finite(raw)
        need(raw == r["official_30"] and all(z["official_30_finite"] is finite for z in (o,r)),
             "official value")
        if name == "strong":
            need(finite and 0 <= raw <= 1 and "exception" not in o, "strong original")
            original = "PASS"
        else:
            need(raw == "nan" and o["reason"] == "ADEval curve integral mismatch", "ramp NaN")
            original = "FAIL"
        for k in ("positive","negative"):
            need(len(r[k]) == 2 and all(len(h)==52 and all(math.isfinite(v) and v>=0 for v in h)
                                        for h in r[k]), "observed histogram layout")
        for limit in (.30,.05):
            try:
                ev.integral(r["positive"],r["negative"],limit)
            except ValueError as exc:
                need("object histograms" in str(exc), "unexpected rejection")
            else:
                raise ValueError("unexpected integration of incompatible histograms")
        need(r["exception"] == "ValueError" and r["reason"] == "invalid 50-bin ADEval histogram",
             "CUDA first error")
    need(o["status"] == original and r["status"] == "FAIL", "cell status")
    return original


def verify():
    m,v,r,e = [rev.plain((here/(k+".json")).read_bytes())
               for k in ("metrics","validation","receipt","execution")]
    need(m["versions"] == dict(ev.PIN, torch="2.2.2+cu121", cuda="12.1"), "runtime")
    need(len(v["tests"])==28 and v["command_exit"]==[0,0,0,1]
         and all(any(t.startswith(name+" ") for t in v["tests"]) for name in
                 ("test_unavailable_with_consistent_hashes_cannot_pass",
                  "test_contradictory_dev_counts_and_stop")), "regression ledger")
    need(e["clean_after"] is True and e["producer"]==v["producer"]==producer
         and e["command_exit"]==r["audit_exit"]==1 and e["free_after"]>=30*ev.GIB
         and 0 < e["elapsed_seconds"] <= 14400 and 0 < e["output_bytes"] <= 20*ev.GIB
         and 0 < e["peak_child_rss_bytes"] <= 8*ev.GIB and m["peak_cuda_allocated_bytes"]>0,
         "collector")
    status = ev.validate(m,v)
    n = sum(cell(c,m["versions"])=="PASS" for c in m["cases"])
    need(n==2 and status==r["status"]==r["metric_library_status"]==ev.IMPLEMENTATION, "verdict")
    history = rev.audit_history()
    for name in rev.HIST[:4]:
        need(rev.lf(Path(rev.LEDGER,name).read_bytes())==history["historic_hashes"][name],name)
    need(rev.git("merge-base",start,"HEAD").decode().strip()==start
         and rev.git("rev-parse",start+"^").decode().strip()==producer
         and rev.git("rev-parse",producer+"^").decode().strip()==rev.ROUND,"ancestry")
    cfg = Path(rev.CONFIG).read_bytes()
    meta = rev.plain(cfg)
    need(rev.lf(cfg)==rev.lf(rev.show(producer,rev.CONFIG)) and len(meta["bindings"])==27,
         "freeze-v3")
    current = {}
    for name,digest in meta["bindings"].items():
        need(rev.lf(rev.show(producer,name))==digest,name)
        current[name]=rev.lf(Path(name).read_bytes())
    hashes={k:rev.lf((here/k).read_bytes()) for k in ("metrics.json","validation.json")}
    check = rev.verify_revision(meta,r,current=current,commit_ref=producer,output=hashes,
                               config_hash=rev.lf(cfg),starts_at=rev.ROUND)
    return dict(check, old_bindings=history["old_bindings"], previous_bindings=history["previous_bindings"],
                tests=len(v["tests"]),original=dict(run=8,passed=n,failed=8-n,not_run=0),
                revision=dict(run=8,passed=0,failed=8,not_run=0), cuda_histogram_length=52,
                required_length=51, independent_integrals_completed=0, prediction_seals=0, draws=0,
                outputs=hashes,receipt_lf_sha256=rev.lf((here/"receipt.json").read_bytes()))


if __name__=="__main__":
    result=verify()
    archive=here/"audit.json"
    if archive.exists():
        need(result==rev.plain(archive.read_bytes()),"audit summary changed")
    print(json.dumps(result,indent=2,sort_keys=True))
