"""TASK-024B: independent CPU-only audit of the sealed TASK-021 V3 public trace.

No network, feature arrays, predictions, participant IDs, GPU calls, old result
generator or timing replay. Read the specified Git object, not the working tree.
Requires Python 3.9+, NumPy >=1.22, Git and the sibling commit locally.
"""
import argparse
import csv
import hashlib
import io
import json
import math
import re
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np

REF = "0b91d494c0e6650ba6dbfa3052956c8b243b1ac6"
BASE = "results/inference_efficiency_v3/"
REPO = "xinnan369/anomaly"
CATS = ("Bird", "Car", "Cube", "Dice", "Doll", "Holder", "Motor", "Ring", "Teapot", "Tube")
METHODS = ("A", "B", "P", "C20", "B40")
ENC = dict(zip(METHODS, (10, 20, 20, 20, 40)))  # per view
COUNTS = {c: 5 if c == "Dice" else 6 for c in CATS}
FIELDS = ("category", "ordinal", "round", "position", "method", "seconds", "reads", "encoded")
ORDER, SEED, DRAWS = 420210, 420211, 10000


def require(ok, message):
    if not ok:
        raise ValueError(message)


def dump_csv(out, name, rows):
    require(bool(rows), "empty output: " + name)
    with (out / name).open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def dump_json(out, name, value):
    with (out / name).open("w", encoding="utf-8", newline="\n") as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write("\n")


class Inputs:
    def __init__(self, repo):
        self.repo, self.manifest = str(repo), {}

    def get(self, path, role="V3 trace"):
        raw = subprocess.check_output(["git", "-C", self.repo, "show", REF + ":" + path])
        self.manifest[path] = dict(
            repository=REPO, commit=REF, path=path, bytes=len(raw),
            sha256=hashlib.sha256(raw).hexdigest(),
            git_blob_sha1=hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest(),
            scope="Public immutable file; TASK-024B read-only", role=role)
        return raw

    def j(self, filename, role="V3 trace"):
        return json.loads(self.get(BASE + filename, role))


def schedule():
    rng = np.random.Generator(np.random.PCG64(ORDER))
    for c in CATS:
        for i in range(COUNTS[c]):
            first = rng.permutation(METHODS).tolist()
            for rnd in range(5):
                order = first[rnd:] + first[:rnd]
                for pos, m in enumerate(order):
                    yield c, i, rnd, pos, m


def read_ledger(raw):
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8")))
    require(tuple(reader.fieldnames) == FIELDS, "ledger header")
    rows = list(reader)
    expected = list(schedule())
    require(len(rows) == len(expected) == 1475, "incomplete/extra ledger")
    arrays = {c: np.full((COUNTS[c], 5, 5), np.nan) for c in CATS}
    for row, want in zip(rows, expected):
        for k in ("ordinal", "round", "position", "reads", "encoded"):
            row[k] = int(row[k])
        row["seconds"] = float(row["seconds"])
        key = tuple(row[k] for k in FIELDS[:5])
        require(key == want, "schedule, identity, repeat or position mismatch")
        c,i,r,_,m = want
        require(row["reads"] == 120 and row["encoded"] == ENC[m]*12, "ledger budget")
        require(math.isfinite(row["seconds"]) and row["seconds"] > 0, "invalid measured time")
        arrays[c][i,r,METHODS.index(m)] = row["seconds"]
    require(all(np.isfinite(a).all() for a in arrays.values()), "missing cell")
    return rows, arrays


def eqcdf_quantiles(values, counts, q=(.5, .95)):
    # Each class gets equal probability. Under the frozen inverted empirical CDF,
    # the two ranks need no interpolation, unlike the within-class quantiles.
    multiple = math.lcm(*counts)
    replicated = np.concatenate([np.repeat(x, multiple//len(x)) for x in values])
    return [float(np.sort(replicated)[math.ceil(float(p)*len(replicated))-1]) for p in q]


def stats(arrays):
    item = {c: np.median(raw, axis=1) for c,raw in arrays.items()}
    classmean = np.vstack([item[c].mean(axis=0) for c in CATS])
    macro = classmean.mean(axis=0)
    pooled = []
    per = []
    contrasts = []
    for j,m in enumerate(METHODS):
        median,p95 = eqcdf_quantiles([item[c][:,j] for c in CATS], list(COUNTS.values()))
        pooled.append(dict(method=m,objects=59,classes=10,reps_per_item=5,
                           mean_s=float(macro[j]),median_s=median,p95_s=p95,
                           serial_objects_per_s=float(1/macro[j]),
                           equivalent_s_per_view=float(macro[j]/12),encodes_per_view=ENC[m]))
    for ix,c in enumerate(CATS):
        for j,m in enumerate(METHODS):
            v = item[c][:,j]
            q = np.quantile(v,[.5,.95],method="linear")
            per.append(dict(category=c,method=m,objects=len(v),reps_per_item=5,mean_s=float(v.mean()),
                            median_s=float(q[0]),p95_s=float(q[1])))
        omit = np.delete(classmean, ix, axis=0).mean(axis=0)
        contrasts.append(dict(category=c,objects=COUNTS[c],c20_s=classmean[ix,3],b40_s=classmean[ix,4],
                              saving_pct=100*(1-classmean[ix,3]/classmean[ix,4]),
                              leave_out_n_classes=9,leave_out_n_objects=59-COUNTS[c],
                              leave_out_saving_pct=100*(1-omit[3]/omit[4])))
    rng = np.random.Generator(np.random.PCG64(SEED))
    # All five methods share the same resampled whole-object indices within class.
    boot = np.mean([v[rng.integers(len(v),size=(DRAWS,len(v)))].mean(axis=1)
                    for v in (item[c] for c in CATS)],axis=0)
    ci = np.quantile(100*(1-boot[:,3]/boot[:,4]), [.025,.975], method="linear").tolist()
    return pooled, per, contrasts, dict(saving_pct=float(100*(1-macro[3]/macro[4])),
        speed_ratio=float(macro[4]/macro[3]),ci_low_pct=ci[0],ci_high_pct=ci[1],
        threshold_pct=30,point_meets_30pct=bool(100*(1-macro[3]/macro[4])>=30),
        lower_bound_meets_30pct=ci[0]>=30,bootstrap_draws=DRAWS,bootstrap_seed=SEED)


def canonical_bank(reg,m):
    all_lamps = list(range(10))
    phases = [0] if m == "A" else [0,1,2,3]
    require([(r["view"],r["phase"]) for r in reg] == [(v,p) for v in range(12) for p in phases],
            "bank view/phase order")
    for b in reg:
        p = b["phase"]
        lamps = b["lamps"]
        require(len(set(lamps))==len(lamps) and set(lamps)<=set(all_lamps), "lamp keys")
        expect = [18,len(lamps),32-int(p in (2,3)),32-int(p in (1,3)),768]
        require(b["shape"]==expect, "bank shape")
        require(b["bytes"]==2*math.prod(expect)+128 and math.isfinite(b["gamma"]) and b["gamma"]>0,
                "FP16 NPY bytes/header/gamma")
        require(re.fullmatch(r"[a-f0-9]{64}",b["sha256"]) is not None,"digest syntax")
    for v in range(12):
        ls = [row["lamps"] for row in reg if row["view"]==v]
        require(sum(map(len,ls))==ENC[m],"effective encodings per view")
        if m in ("A","B40"):
            require(all(x==all_lamps for x in ls),"full illumination set")
        elif m in ("B","P"):
            require(ls[0]==all_lamps and sorted(ls[1]+ls[2]+ls[3])==all_lamps,
                    "greedy selected subgroups")
        else:
            require(all(len(x)==5 for x in ls) and ls[0]==ls[3] and ls[1]==ls[2]
                    and sorted(ls[0]+ls[1])==all_lamps, "C20 OD/HV assignment")
    keys = [[r["view"],r["phase"],r["lamps"]] for r in reg]
    flat = [[v,p,l] for v,p,lamps in keys for l in lamps]
    return keys, [flat[i:i+20] for i in range(0,len(flat),20)]


def check_trace(t, reg, canon, m):
    keys, batches = canon
    require(t["reads"] == 120 and t["encoded"] == 12*ENC[m],"input trace")
    require(t["match_keys"]==t["reference_keys"]==keys and t["encode_batches"]==batches,
            "actual lamp/phase/batch trace does not match deployed bank")
    require(t["batch_shapes"] == [[len(a),3,448,448] for a in batches], "actual batch shape")
    require(t["reference_blob_sha256"]==[r["sha256"] for r in reg]
            and t["reference_sizes"]==[r["bytes"] for r in reg]
            and t["referenced_bytes"]==sum(r["bytes"] for r in reg), "reference binding")


def audit(repo, out):
    inp = Inputs(repo)
    for path in ("instructions/TASK-021.md","instructions/TASK-021-RECOVERY.md",
            "instructions/TASK-021-RECOVERY-V3.md","reports/TASK-021-INFERENCE-EFFICIENCY.md",
            "reports/TASK-021-RECOVERY-V2.md","reports/TASK-021-RECOVERY-V3.md"):
        inp.get(path, "Frozen protocol / historical outcome")
    fail1=json.loads(inp.get("results/inference_efficiency/gate-failure.json","V1 observed stop"))
    fail2=json.loads(inp.get("results/inference_efficiency_v2/fit-failure.json","V2 observed stop"))
    require(fail1["stage"]=="gate" and fail2["stage"]=="probe" and
            all("BLOCKED_NUMERIC" in f["error"] for f in [fail1,fail2]),"failure history")
    ledger_bytes = inp.get(BASE+"bench/latency.csv")
    rows, raw = read_ledger(ledger_bytes)
    overall, perclass, contrasts, primary = stats(raw)
    register=inp.j("bench/bank-bindings.json"); gate_register=inp.j("gate/bank-gate-bindings.json")
    require(register==gate_register==inp.j("bench/bank-gate-bindings.json"),"gate/main bank mismatch")
    actual=inp.j("bench/budgets.json")
    execution=inp.j("bench/execution.json"); run=inp.j("bench/run.json")
    published=inp.j("bench/timings.json","Historical estimates for difference check only")
    costs=inp.j("bench/costs.json"); diagnostics=inp.j("bench/diagnostics.json")
    warm=inp.j("bench/warmups.json"); gate=inp.j("gate/gate.json"); fit=inp.j("fit-probe.json")
    require(run["gate_sha256"] == inp.manifest[BASE+"gate/gate.json"]["sha256"],"bench gate bytes")
    require(gate["pass"] and gate["bank_sha256"]==inp.manifest[BASE+"gate/bank-gate-bindings.json"]["sha256"],"gate")
    require(len(fit["checks"])==64 and fit["pass"] and all(k["passed"] for k in fit["checks"]),"fit")
    for record in fit["checks"]:
        for k in ("lamp","grid"):
            if k in record and isinstance(record[k],dict):
                require(record[k]["max_abs"]<=2e-6,"same-layout fit tolerance")
    require(len(gate["rows"])==50 and len({(x["category"],x["method"]) for x in gate["rows"]})==50,"gate coverage")
    diags=[]; costs_rows=[]; cost_summary=[]; methods_res=[]; amps=[]; warm_rows=[]; dates=[]
    resource_keys=("allocated","reserved","host_rss")
    query_peaks={m:{k:0 for k in resource_keys} for m in METHODS}
    diffs=[]
    def compare(table,category,method,metric,new,old,tol=1e-10):
        diff=float(new)-float(old)
        diffs.append(dict(source_table=table,category=category,method=method,stat=metric,
                independently_computed=float(new),historical=float(old),signed_difference=diff,
                tolerance=tol,pass_within_tolerance=abs(diff)<=tol))
        require(abs(diff)<=tol,"discrepancy: "+metric)
    nget=inp.j("publication/normalized-setup.json")
    old_am=[inp.j("publication/amortization.json"),inp.j("publication/amortization-frozen-configuration.json")]
    orig_stages=inp.j("publication/split-stage-seconds.json")
    orig_warm=inp.j("publication/excluded-warmup-seconds.json")
    historical_ap=inp.j("publication/historical-ap.json","Previously published seen-test context; not recomputed")
    gate_rows={(g["category"],g["method"]):g for g in gate["rows"]}
    for c in CATS:
        f=inp.j("bench/complete-"+c+".json")
        local_rows=[row for row in rows if row["category"]==c]
        require(f["category"]==c and f["gate_sha256"]==run["gate_sha256"] and
                f["production"]==execution["production"]==run["production"],"class seal "+c)
        require(f["ledger"]==local_rows and f["budget"]==actual[c] and
                f["costs"]==costs[c] and f["bindings"]==register[c] and
                f["warmups"]==warm[c] and f["diagnostics"]==diagnostics[c], "class receipt "+c)
        dates.append(dict(category=c,rows=len(local_rows),objects=COUNTS[c],
            ready_utc=f["class_ready_utc"],complete_utc=f["completed_utc"]))
        require(register[c]["B"]==register[c]["P"] and costs[c]["P"]["shared_with"]=="B","B/P reuse")
        for m in METHODS:
            bank=register[c][m]; canon=canonical_bank(bank,m)
            gr=inp.j("gate/gate-"+c+"-"+m+".json")
            require(gr["bank"]==bank and gr["arithmetic"]==gate_rows[c,m],"gate binding "+c+"/"+m)
            check_trace(gr["trace"],bank,canon,m)
            g=gr["arithmetic"]
            require(g["pass"] and 0<=g["distances"]<=2e-6 and 0<=g["native_or_63"]<=2e-6
                    and 0<=g["pixel"]<=1e-5 and (m!="P" or g["historical_P_changed_pixels"]==0),
                    "original map tolerance/P controls")
            check_trace(warm[c][m]["budget"], bank, canon, m)
            check_trace(diagnostics[c][m]["budget"], bank, canon, m)
            for row,t in zip(local_rows,actual[c]):
                if row["method"]!=m:continue
                check_trace(t,bank,canon,m)
                for k in resource_keys:
                    query_peaks[m][k]=max(query_peaks[m][k],t[k])
            k=costs[c][m]
            require(k["bank_bytes"]==sum(b["bytes"] for b in bank) and
                    [h for _,h in k["bank_digests"]]==[v["sha256"] for v in bank],"setup receipt")
            require(k["bank_reads"]==18*120 and k["bank_encoded"]==18*12*ENC[m],"build sample budget")
            require(k["gamma_seconds"] is None and (m!="C20" or k["design_seconds"]==k["fit_design"]["seconds"]),"unknown fit charges")
            require((nget[c][m]["gamma_seconds"] or {}).get("status")=="included" if m=="C20" else True,"gamma charge")
            costs_rows.append(dict(category=c,method=m,bank_bytes=k["bank_bytes"],
                shared_bank_group="B/P" if m in ("B","P") else m,
                reference_files=k["files"],bank_build_s=k["bank_seconds"],
                bank_verification_s=k["bank_verification_seconds"],design_s=k["design_seconds"] if m=="C20" else "not_applicable",
                gamma_standalone_s="included_in_design" if m=="C20" else "NA",
                bank_build_peak_host_B=k["peak_host_rss"],bank_build_peak_allocated_B=k["allocated"],
                bank_build_peak_reserved_B=k["reserved"]))
            st=diagnostics[c][m]
            require(st["segments"]==orig_stages[c][m] and warm[c][m]["seconds"]==orig_warm[c][m],"diagnostic witness")
            diags.append(dict(category=c,method=m,**st["segments"],diagnostic_wall=st["diagnostic_wall"],
                              unassigned=st["unassigned"]))
            warm_rows.append(dict(category=c,method=m,excluded_warmup_s=warm[c][m]["seconds"]))
            tq=next(a["mean_s"] for a in perclass if a["category"]==c and a["method"]==m)
            for si,mode in enumerate(("from_scratch","provided_configuration")):
                s=(k["bank_seconds"]+(k["design_seconds"] if si==0 else 0)) if si==1 or m=="C20" else None
                original=old_am[si]["by_category"][c]["methods"][m]
                require((s is None)==(original["setup_seconds"] is None),"unknown setup")
                for n in (1,10,100,1000):
                    total=s+n*tq if s is not None else None
                    old=original["by_volume"][str(n)]["total_seconds"]
                    require((total is None and old is None) or (total is not None and old is not None
                            and math.isclose(total,old,rel_tol=2e-14,abs_tol=1e-10)), "amortization")
                    amps.append(dict(category=c,method=m,scenario=mode,query_count=n,
                        setup_s=s if s is not None else "NA",query_s=tq,
                        total_s=total if total is not None else "NA",
                        amortized_s=total/n if total is not None else "NA"))
        existing=old_am[0]["by_category"][c]["c20_vs_b40"]; fixed=old_am[1]["by_category"][c]["c20_vs_b40"]
        require(existing["first_integer_with_durable_saving"] is None and existing["status"]=="unknown_setup",
                "no measured from-scratch break-even")
        cc=next(a for a in contrasts if a["category"]==c)
        durable=cc["c20_s"]<cc["b40_s"] and costs[c]["C20"]["bank_seconds"]+cc["c20_s"] < costs[c]["B40"]["bank_seconds"]+cc["b40_s"]
        require(durable and fixed["first_integer_with_durable_saving"]==1,"conditional cost")
    for m in METHODS:
        cc=[z for z in costs_rows if z["method"]==m]
        require(len({z["bank_bytes"] for z in cc})==1,"nonconstant bank bytes")
        cost_summary.append(dict(method=m,storage_bytes_per_class=cc[0]["bank_bytes"],
            mean_bank_build_s=np.mean([z["bank_build_s"] for z in cc]),
            mean_bank_verification_s=np.mean([z["bank_verification_s"] for z in cc]),
            mean_design_s=np.mean([z["design_s"] for z in cc]) if m=="C20" else "not_applicable",
            independent_gamma_s="included_in_design" if m=="C20" else "NA",
            conditional_frozen_break_even_C20_vs_B40="1 item in all ten classes" if m=="C20" else "not_applicable",
            full_from_scratch_break_even_C20_vs_B40="NA" if m=="C20" else "not_applicable"))
        p=query_peaks[m]
        methods_res.append(dict(method=m,record="main_timed_query_trace",
            allocated_B=p["allocated"],reserved_B=p["reserved"],host_process_high_water_B=p["host_rss"]))
    for metric, name in [("saving_pct","saving_pct_c20_vs_b40"),("speed_ratio","speedup_b40_over_c20")]:
        compare("timings.json","ALL","C20/B40",metric,primary[metric],published[name])
    for i, key in enumerate(("ci_low_pct","ci_high_pct")):
        compare("timings.json","ALL","C20/B40",key,primary[key],published["saving_pct_paired_ci95"][i])
    for arr,macroflag in [(overall,True),(perclass,False)]:
        for v in arr:
            c=v.get("category","ALL"); m=v["method"]
            ref=published["overall"][m] if macroflag else published["by_category"][c]["methods"][m]
            for field,k in (("mean_s","mean_seconds"),("median_s","median_seconds"),("p95_s","p95_seconds")):
                compare("timings.json",c,m,field,v[field],ref[k])
    for r in contrasts:
        c=r["category"]
        compare("timings.json",c,"C20/B40","class_saving_pct",r["saving_pct"],published["by_category"][c]["saving_pct"])
        compare("timings.json",c,"C20/B40","leave_one_class_out_saving_pct",r["leave_out_saving_pct"],published["by_category"][c]["leave_this_category_out_saving_pct"])
    # Validate sealed receipt hashes, not environment hardware or private payloads.
    digests=execution["output_sha256"]
    for filename,digest in digests.items():
        full=BASE+"bench/"+filename
        if full not in inp.manifest: inp.get(full,"Sealed benchmark receipt digest")
        require(inp.manifest[full]["sha256"]==digest,"sealed hash "+filename)
    methods_res.append(dict(method="ALL",record="published_bench_execution_receipt",
        allocated_B=execution["allocated"],reserved_B=execution["reserved"],host_process_high_water_B=execution["peak_host_rss"]))
    positions=Counter((r["position"],r["method"]) for r in rows)
    require(set(positions.values())=={59} and len(positions)==25, "position balance")
    proof=dict(source_commit=REF, decision="ENGINEERING_POINT_TARGET_MET" if primary["point_meets_30pct"] else "NOT_MET",
        **primary,objects=59,classes=10,normal_fit_per_class=18,normal_fit_total=180,
        distinct_development_views=59*12,repeats_per_item_method=5,method_order=list(METHODS),
        production_commit=execution["production"],order_seed=ORDER,timed_rows=len(rows),
        aggregate_reads=sum(r["reads"] for r in rows),timed_view_operations=len(rows)*12,
        aggregate_encoded=sum(r["encoded"] for r in rows),observations_per_method_position=59,
        method_bank_identities=50,fit_checks=64,development_checks=50,
        max_gate_lamp=float(max(g["distances"] for g in gate["rows"])),
        max_gate_native=float(max(g["native_or_63"] for g in gate["rows"])),
        max_gate_pixel=float(max(g["pixel"] for g in gate["rows"])),
        max_P_changed_pixels=int(max(g["historical_P_changed_pixels"] for g in gate["rows"] if g["method"]=="P")),
        min_class_saving_pct=min(x["saving_pct"] for x in contrasts),max_class_saving_pct=max(x["saving_pct"] for x in contrasts),
        min_leave_out_pct=min(x["leave_out_saving_pct"] for x in contrasts),max_leave_out_pct=max(x["leave_out_saving_pct"] for x in contrasts),
        benchmark_environment=execution["environment"],excluded_model_startup_s=execution["model_startup_including_binding_s"],
        primary_query_units="seconds per complete raw RGB twelve-view normal-development item to host output maps",
        sealed_dataset_images_or_embeddings_read_in_this_recomputation=0,hardware_replayed=False,
        all_original_differences_checked=len(diffs),max_abs_historical_difference=max(abs(d["signed_difference"]) for d in diffs),
        from_scratch_break_even="NA",conditional_supplied_gamma_design_break_even="one item in every class",
        historical_accuracy_source=historical_ap["source"],historical_accuracy_scope=historical_ap["scope"])
    require(proof["aggregate_reads"]==177000 and proof["aggregate_encoded"]==389400, "sums")
    out.mkdir(parents=True,exist_ok=True)
    dump_json(out,"audit.json",proof)
    for nm,table in (("overall.csv",overall),("by-class.csv",perclass),("leave-one-class-out.csv",contrasts),
            ("original-vs-recomputed.csv",diffs),("offline-cost-by-class.csv",costs_rows),
            ("offline-cost-summary.csv",cost_summary),("peak-resources.csv",methods_res),("stage-diagnostics-seconds.csv",diags),
            ("excluded-warmups.csv",warm_rows),("amortization.csv",amps),("receipt-coverage.csv",dates),
            ("source-manifest.csv", [inp.manifest[p] for p in sorted(inp.manifest)])):
        dump_csv(out,nm,table)
    return proof


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo",type=Path,default=Path("."))
    parser.add_argument("--out",type=Path,default=Path("results/task024/efficiency"))
    a=parser.parse_args()
    print(json.dumps(audit(a.repo,a.out),indent=2))