"""TASK-025C staged local runner. No network calls, no test-label imports before seal."""
import argparse, hashlib, json, os, re, subprocess, sys, time
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
CLASSES=("gear","screw")
LAMPS=tuple(range(501,513))
GROUPS={4:3,6:2,8:3,12:1}
METHODS=("A","B","R","C","Full","P")
PHASES=("O","H","V","D")

def need(ok,msg):
    if not ok: raise ValueError(msg)

def sha(p):
    h=hashlib.sha256()
    with Path(p).open("rb") as f:
        for block in iter(lambda:f.read(1<<20),b""):h.update(block)
    return h.hexdigest()

def _pairs(p):
    z=dict(p);need(len(z)==len(p),"duplicate JSON keys");return z

def load(p):
    return json.loads(Path(p).read_text(encoding="utf-8"),object_pairs_hook=_pairs)

def dump(p,obj):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+".tmp")
    tmp.write_text(json.dumps(obj,sort_keys=True,allow_nan=False,indent=2)+"\n",encoding="utf-8")
    os.replace(tmp,p)

def arrayfile(p,arrays):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(".tmp")
    with tmp.open("wb") as f:np.savez(f,**arrays)
    os.replace(tmp,p)

def log(event,**details):
    print(json.dumps(dict(event=event,time=time.time(),**details),sort_keys=True,allow_nan=False),flush=True)

def code_manifest():
    # Include all code controlling feature kernels and gate/score semantics, not public results.
    fs=list((ROOT/"tools"/"task025c").glob("*.py"))
    phase=ROOT/"tools"/"attribution"/"phase_math.py"
    if not phase.exists():
        import importlib.util
        external=Path(importlib.util.find_spec("tools.attribution.phase_math").origin)
        phase_digest=sha(external)
    else:phase_digest=sha(phase)
    fs += [p for p in (ROOT/"instructions"/"TASK-025C.md",ROOT/"results"/"task025c"/"protocol.json") if p.exists()]
    return {**{str(p.relative_to(ROOT)).replace("\\","/"):sha(p) for p in sorted(fs)},
            "tools/attribution/phase_math.py":phase_digest}

def freeze_code(w,commit):
    """Bind execution to a repository protocol commit. Check all tracked execution inputs
    against git object where present. Synthetic dry runs do not require Git. Real acquisition cannot use a staging snapshot."""
    need(re.fullmatch(r"[0-9a-f]{40}",commit or ""),"frozen full protocol commit required")
    files=code_manifest();f=w/"code.json";obj=dict(commit=commit,files=files)
    if f.exists():need(load(f)==obj,"execution code changed")
    else:
        git=subprocess.run(["git","-C",str(ROOT),"rev-parse","--show-toplevel"],capture_output=True,text=True)
        need(git.returncode==0 and Path(git.stdout.strip()).resolve()==ROOT,"actual run requires checked-out verified protocol commit")
        for rel,digest in files.items():
            subprocess.run(["git","-C",str(ROOT),"ls-files","--error-unmatch",rel],check=True,capture_output=True)
            expected=subprocess.check_output(["git","-C",str(ROOT),"show",f"{commit}:{rel}"])
            # Windows checkout may use CRLF; match only byte exact or known line-ending conversion.
            need(hashlib.sha256(expected).hexdigest()==digest or
                 hashlib.sha256(expected.replace(b"\r\n",b"\n").replace(b"\n",b"\r\n")).hexdigest()==digest,
                 "frozen source hash differs from commit: "+rel)
        dump(f,obj)
    return obj

def check_code(w):
    f=load(w/"code.json");need(f["files"]==code_manifest(),"code/hash drift")
    return f

def manifests(w):
    allrows={r:load(w/f"manifest_{r}.json") for r in ("fit","cal","test")}
    ids=set()
    for role,rows in allrows.items():
        for c in CLASSES:
            rr=[r for r in rows if r["category"]==c]
            need(len(rr)=={"fit":10,"cal":6,"test":38}[role],"bad role size")
            for r in rr:
                ident=r["object_id"];need(re.fullmatch("[a-f0-9]{24}",ident) and ident not in ids,"identity leakage")
                ids.add(ident);need(r["view"]==0 and set(r["frames"])==set(map(str,LAMPS)),"lamp/view mismatch")
                need(set(r.get("frame_sha256",{}))==set(r["frames"]),"anonymous input hash contract")
        need(len(rows)=={"fit":20,"cal":12,"test":76}[role],"bad category count")
    return allrows

def frame_hashes(w):
    return {r:sha(w/f"manifest_{r}.json") for r in ("fit","cal","test")}

def read_frames(w,rows):
    from .extract import frame_gray
    out=[]
    for r in rows:
        one=[]
        for l in LAMPS:
            s=str(l);q=(w/r["frames"][s]).resolve()
            need(q.is_relative_to((w/"anonymous_inputs").resolve()) and q.is_file() and not q.is_symlink(),"unsafe input path")
            need(sha(q)==r["frame_sha256"][s],"anonymous source changed")
            one.append(frame_gray(q))
        out.append(one)
    return np.asarray(out,dtype=np.uint8)

def byclass(rows,c):return sorted([r for r in rows if r["category"]==c],key=lambda x:x["object_id"])
def ids(rows):return [r["object_id"] for r in rows]
def group_key(L,g):return f"{L}-{g}"
def groups():
    from .method import lamp_groups
    for L,n in GROUPS.items():
        for g,lamps in enumerate(lamp_groups(L)):
            yield group_key(L,g),L,g,lamps

def phase_features(net,frames,device="cuda"):
    from .method import encode
    return {p:encode(net,frames,p,batch_size=4,device=device) for p in PHASES}

def reference_scores(features,bank,design,qids,refids,fit=False,device="cuda"):
    from .method import distances
    lamps=tuple(design["lamps"]);ii=[LAMPS.index(l) for l in lamps]
    native={}
    for p in PHASES:
        q=features[p][:,ii];r=bank[p][:,ii]
        d=distances(q,r,design["gamma"][p],qids,refids,fit=fit,device=device)
        native.update({(l,p):d[:,j] for j,l in enumerate(lamps)})
    return native

def predict(native,design,*,small=False):
    from .method import predict_maps,selected_map,Native,transfer
    m,d=predict_maps(native,design)
    # Selected path is given ONLY the inputs that method may access; unrelated fields
    # do not exist, not simply masked in the full-path tensor.
    for method in ("C","R"):
        keys=list(map(tuple,design["selected"][method]))
        selected={k:native[k] for k in keys}
        _,a=selected_map(selected,design,method)
        need(np.array_equal(a,m[method]),"selected route differs")
    if small:
        # Reduced evaluation lattice for speed only, preserving P exact multiset on that lattice.
        m={k:np.ascontiguousarray(v[::10,::10]) for k,v in m.items() if k!="P"}
        m["P"]=transfer(m["A"],m["B"])
    return m,d

def accumulate(native,design,*,small=False):
    k=next(iter(native));n=len(native[k]);out={m:[] for m in METHODS};diag=[]
    for i in range(n):
        maps,d=predict({k:v[i] for k,v in native.items()},design,small=small)
        for m in METHODS:out[m].append(maps[m])
        diag.append(d)
    return {k:np.stack(v) for k,v in out.items()},diag

def fit(w,code,weights):
    from .isolated import assert_role
    assert_role(w)
    from .method import model, gamma_samples, group_gamma, align_fit, fit_design, calibration_cuts, distances
    import torch
    started=time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    check_code(w);rows=manifests(w);need(not (w/"seal.json").exists(),"already sealed")
    replay=load(w/'replay_receipt.json')
    need(replay.get('status')=='EXACT_BLIND_INPUT_REPLAY' and replay['manifest_roles']==3 and replay['input_frames']==1296 and
         replay['whole_cohort_commitment_matches'] and not replay['prior_maps_or_fits_reused'],'R4 blind input replay receipt missing')
    replay_sha=sha(w/"replay_receipt.json");custody_sha=sha(w/"custody_receipt.json")
    custody_receipt=load(w/"custody_receipt.json")
    need(custody_receipt["role"]=="R2_NATIVE_BLIND_CUSTODY" and
         custody_receipt.get("mask_decoding")=="R3_AUTHOR_AUC_BOOLEAN_SUPPORT","real custody gate or R3 encoding receipt missing")
    fitdir=w/"fit_cache";fitdir.mkdir(exist_ok=True)
    if (fitdir/"frozen.json").exists():
        check_fit(w);log("fit_already_frozen");return
    net=model(code,weights);frozen={}
    for ci,c in enumerate(CLASSES):
        rr=byclass(rows["fit"],c);cal=byclass(rows["cal"],c)
        bank=phase_features(net,read_frames(w,rr))
        calfeat=phase_features(net,read_frames(w,cal))
        cache=fitdir/f"{c}.npz";arrayfile(cache,bank)
        gam={p:gamma_samples(bank[p],lamps=LAMPS) for p in PHASES}
        designs={}
        for gk,L,g,lamps in groups():
            base=dict(lamps=lamps,gamma={p:group_gamma(gam[p],lamps) for p in PHASES})
            loo=reference_scores(bank,bank,base,ids(rr),ids(rr),fit=True)
            des=fit_design(align_fit(loo,lamps),lamps,ci,group_index=g);des["gamma"]=base["gamma"]
            # Compare a directly encoded normal complete group with the all-lamp cache.
            # Re-encoding same batch composition independent from bank preserves fixed numerical kernel.
            if gk=="6-0":
                ii=[LAMPS.index(l) for l in lamps]
                replay=phase_features(net,read_frames(w,rr)[:,ii])
                for p in PHASES:
                    need(np.array_equal(replay[p],bank[p][:,ii]),"group-direct feature replay failed")
                    direct=distances(replay[p],replay[p],base["gamma"][p],ids(rr),ids(rr),fit=True,device="cuda")
                    need(all(np.array_equal(direct[:,j],loo[l,p]) for j,l in enumerate(lamps)),
                         "group-direct cache LOO drift")
                del replay,direct
            calnative=reference_scores(calfeat,bank,des,ids(cal),ids(rr))
            cal_maps,_=accumulate(calnative,des)
            des["cuts"]=calibration_cuts(cal_maps);designs[gk]=des
            log("group_fitted",category=c,L=L,group=g)
        frozen[c]=dict(bank_sha256=sha(cache),fit_ids=ids(rr),groups=designs,
                       physical_fit_and_cal_encodings=(10+6)*12*4,
                       duplicate_normal_cache_replay_encodings=10*6*4, bank_bytes=cache.stat().st_size)
    dump(fitdir/"frozen.json",dict(code=check_code(w),manifests=frame_hashes(w),custody_sha256=custody_sha,replay_sha256=replay_sha,
         model_weight_sha256=sha(weights),classes=frozen,state="FROZEN_PRETEST",
         actual_fit_wall_seconds=time.perf_counter()-started,
         peak_device_bytes=torch.cuda.max_memory_allocated(),
         environment={"torch":torch.__version__,"cuda_runtime":torch.version.cuda,
                      "gpu":torch.cuda.get_device_name(),"python":sys.version.split()[0]}))
    log("calibration_and_sampling_frozen")

def check_fit(w):
    f=load(w/"fit_cache"/"frozen.json")
    need(f["state"]=="FROZEN_PRETEST" and f["code"]==check_code(w) and f["manifests"]==frame_hashes(w),"fit freeze changed")
    need(f["custody_sha256"]==sha(w/"custody_receipt.json"),"custody receipt changed after admission")
    need(f.get("replay_sha256")==sha(w/"replay_receipt.json"),"cohort replay receipt changed after admission")
    for c in CLASSES:need(sha(w/"fit_cache"/f"{c}.npz")==f["classes"][c]["bank_sha256"],"normal bank changed")
    return f

def each_prediction(w,code,weights):
    from .isolated import assert_role
    assert_role(w)
    from .method import model
    f=check_fit(w);need(sha(weights)==f["model_weight_sha256"],"weight drift")
    rows=manifests(w);pd=w/"predictions";pd.mkdir(exist_ok=True)
    net=model(code,weights)
    for c in CLASSES:
        cl=f["classes"][c];rr=byclass(rows["test"],c)
        with np.load(w/"fit_cache"/f"{c}.npz",allow_pickle=False) as z:bank={p:z[p] for p in PHASES}
        for i,r in enumerate(rr):
            ident=r["object_id"];file=pd/(ident+".npz");receipt=pd/(ident+".json")
            if receipt.exists():
                rec=load(receipt);need(rec==dict(sha256=sha(file),fit=sha(w/"fit_cache"/"frozen.json")),"resume receipt mismatch")
                validate_prediction(file);log("prediction_reused",category=c,index=i+1);continue
            # Unreceipted output is incomplete; no sealed result overwritten.
            need(not file.exists(),"unreceipted output, manually preserve evidence and quarantine before fixed recovery")
            q=phase_features(net,read_frames(w,[r]));arr={}
            for gk,L,g,lamps in groups():
                des=cl["groups"][gk];d=reference_scores(q,bank,des,[ident],cl["fit_ids"])
                m,diag=predict({k:v[0] for k,v in d.items()},des)
                arr.update({gk+"-"+k:v for k,v in m.items()})
                arr[gk+"-diag"]=np.array([diag[k] for k in DIAG_KEYS],dtype=np.float64)
            arrayfile(file,arr);validate_prediction(file)
            dump(receipt,dict(sha256=sha(file),fit=sha(w/"fit_cache"/"frozen.json")))
            log("prediction_sealed",category=c,index=i+1,total=len(rr))
    seal(w,rows["test"],synthetic=False)

DIAG_KEYS=("node_B","node_R","node_C","pixel_B","pixel_R","pixel_C","full_node_max","full_pixel_max")

def validate_prediction(p,small=False):
    with np.load(p,allow_pickle=False) as z:
        expected={f"{L}-{g}-{m}" for L,n in GROUPS.items() for g in range(n) for m in (*METHODS,"diag")}
        need(set(z.files)==expected,"missing method/group or unexpected data")
        for k in z.files:
            a=z[k];need(np.isfinite(a).all() and a.dtype.kind=="f","nonfinite or invalid map")
            need(a.shape==((8,) if k.endswith("-diag") else ((23,23) if small else (224,224))),"prediction dimensions")

def seal(w,testrows,synthetic=False):
    pd=w/"predictions";members={}
    for r in testrows:
        ident=r["object_id"];p=pd/(ident+".npz")
        validate_prediction(p,synthetic)
        rec=load(pd/(ident+".json"));d=sha(p)
        need(rec==dict(sha256=d,fit=sha(w/"fit_cache"/"frozen.json")),"hash mismatch")
        members[ident]={p.name:d}
    obj=dict(items=members,fit=sha(w/"fit_cache"/"frozen.json"),
             manifests=frame_hashes(w),code=check_code(w),synthetic=synthetic)
    if not synthetic:
        obj["custody_sha256"]=sha(w/"custody_receipt.json")
        frozen=load(w/"fit_cache"/"frozen.json");obj["replay_sha256"]=sha(w/"replay_receipt.json")
        need(obj["custody_sha256"]==frozen["custody_sha256"],"custody seal mismatch")
        need(obj["replay_sha256"]==frozen.get("replay_sha256"),"cohort replay seal mismatch")
    old=w/"seal.json"
    if old.exists():need(load(old)==obj,"seal changed")
    else:dump(old,obj)
    log("blind_prediction_seal",objects=len(members),synthetic=synthetic)
    return obj

def verify_seal(w):
    s=load(w/"seal.json");need(s["code"]==check_code(w) and s["fit"]==sha(w/"fit_cache"/"frozen.json")
        and s["manifests"]==frame_hashes(w),"frozen seal identity mismatch")
    need(s==seal(w,load(w/"manifest_test.json"),s["synthetic"]),"seal full mismatch")
    return s

def unblind(w,archives):
    from .custody import unblind as custodian
    s=verify_seal(w);need(not s["synthetic"],"synthetic cannot unblind external dataset")
    truth=custodian(w,archives,s["items"],w/"predictions")
    p=Path(truth);manifest={p.name:sha(p)}
    for r in load(p).values():
        if r["mask"]:manifest[r["mask"]]=sha(p.parent/r["mask"])
    dump(w/"mask_seal.json",dict(prediction=sha(w/"seal.json"),files=manifest))
    log("one_unblind_complete",objects=len(s["items"]))

def score(w,out,synthetic=False):
    from .score import evaluate
    from .verify_score import verify_primary
    from .custody import mask_array
    from scipy import ndimage
    s=verify_seal(w);need(s["synthetic"]==synthetic,"mixed synthetic-real stage")
    fit=load(w/"fit_cache"/"frozen.json");cohort={};cuts={};diags={}
    if not synthetic:
        tdir=w/"private_truth"/"unblinded";receipt=load(w/"mask_seal.json")
        need(receipt["prediction"]==sha(w/"seal.json"),"mask/prediction freeze mismatch")
        need(all(sha(tdir/k)==v for k,v in receipt["files"].items()),"unblinded data changed")
        truth=load(tdir/"truth.json")
    else:
        truth=load(w/"synthetic_truth.json")
    need(set(truth)==set(s["items"]),"unblinded population differs from prediction seal")
    for c in CLASSES:
        rr=byclass(load(w/"manifest_test.json"),c);labs=[];masks=[];nn=[];pred={L:{g:{m:[] for m in METHODS} for g in range(n)} for L,n in GROUPS.items()}
        dd={str(L):{str(g):[] for g in range(n)} for L,n in GROUPS.items()}
        for r in rr:
            ident=r["object_id"];t=truth[ident];labs.append(t["defect"])
            if synthetic:
                b=np.asarray(t["mask"],dtype=bool);native=b
            else:
                b,native=mask_array(tdir/t["mask"] if t["mask"] else None)
            masks.append(b)
            components,n=ndimage.label(native,structure=np.ones((3,3)));areas=np.bincount(components.ravel(),minlength=n+1)[1:]
            nn.append((int(native.sum()),int(n),int((areas<196).sum()),int(native.any() and not b.any())))
            with np.load(w/"predictions"/(ident+".npz"),allow_pickle=False) as z:
                for L,n in GROUPS.items():
                    for g in range(n):
                        group=group_key(L,g)
                        for m in METHODS:pred[L][g][m].append(z[group+"-"+m])
                        dd[str(L)][str(g)].append(z[group+"-diag"])
        for L,n in GROUPS.items():
            for g in range(n):
                pred[L][g]={m:np.stack(v) for m,v in pred[L][g].items()}
        native_stats=dict(zip(("positive","regions","regions_lt196_native","items_disappeared"),map(int,np.sum(nn,axis=0))))
        cohort[c]=dict(labels=np.array(labs,dtype=np.int32),masks=np.stack(masks),predictions=pred,native_region_summary=native_stats)
        cs=fit["classes"][c]["groups"]
        cuts[c]={L:{g:cs[group_key(L,g)]["cuts"] for g in range(n)} for L,n in GROUPS.items()}
        diags[c]={}
        for L,n in GROUPS.items():
            for g in range(n):
                group=group_key(L,g);z=np.asarray(dd[str(L)][str(g)]);avg=z.mean(axis=0);d=cs[group]
                diags[c][group]=dict(Q_C=d["Q_C"],Q_R=d["Q_R"],Q_ratio=d["Q_ratio"],**dict(zip(DIAG_KEYS,map(float,avg))))
                for scale in ("node","pixel"):
                    t=diags[c][group]
                    for ref in ("B","R"):
                        denom=t[scale+"_"+ref]
                        t[scale+"_C_to_"+ref]=t[scale+"_C"]/denom if denom else None
        log("scoring_inputs_verified",category=c,objects=len(rr))
    report=evaluate(cohort,cuts,diagnostics=diags,draws=10000,synthetic=synthetic)
    verification=verify_primary(cohort,report["primary"],draws=10000)
    report["independent_primary"]=verification
    report["equal_class_error_ratios"]={}
    for group in diags[CLASSES[0]]:
        z={k:float(np.mean([diags[c][group][k] for c in CLASSES])) for k in DIAG_KEYS}
        for scale in ("node","pixel"):
            for ref in ("B","R"):
                z[scale+"_C_to_"+ref]=z[scale+"_C"]/z[scale+"_"+ref] if z[scale+"_"+ref] else None
        report["equal_class_error_ratios"][group]=z
    if not synthetic:
        report["resource_accounting"]={"fit_wall_seconds":fit["actual_fit_wall_seconds"],
             "peak_device_bytes_fit":fit["peak_device_bytes"],"environment":fit["environment"],
             "normal_bank_bytes":sum(v["bank_bytes"] for v in fit["classes"].values()),
             "physical_fit_cal_encodings":sum(v["physical_fit_and_cal_encodings"] for v in fit["classes"].values()),
             "additional_replay_encodings":sum(v["duplicate_normal_cache_replay_encodings"] for v in fit["classes"].values()),
             "physical_test_encodings":len(s["items"])*12*4,
             "prediction_storage_bytes":sum((w/"predictions"/(i+".npz")).stat().st_size for i in s["items"]),
             "logical_cost_is_not_measured_latency":True}
    report["study_scope"]="SYNTHETIC_ONLY" if synthetic else "EXPLORATORY_ONLY"
    report["query_budget_note"]="physical 12x4 features per view; group-dependent distances recomputed; logical budget A=L B/R/C=2L Full=4L P auxiliary; no latency inference"
    out.mkdir(parents=True,exist_ok=True);dump(out/"aggregate.json",report)
    # Machine-readable main comparison rows and simple source-independent plot.
    import csv
    with (out/"lamp_budget.csv").open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=("category","lamps","group","method","formal_primary","budget","ap"))
        writer.writeheader()
        for r in report["rows"]:writer.writerow({k:r[k] for k in writer.fieldnames})
    import html
    hh=['<svg xmlns="http://www.w3.org/2000/svg" width="850" height="500" viewBox="0 0 850 500">',
        '<rect width="850" height="500" fill="white"/>',
        f'<text x="40" y="26" font-size="17">{"SYNTHETIC ONLY" if synthetic else "External exploratory"}: first-group macro AP vs logical encodings</text>']
    for m,color in zip(METHODS,("#4268ac","#5d9664","#767676","#c44732","#8a5899","#ca9a34")):
        v=[x for x in report["macro_mechanism"] if x["group"]==0]
        xy=[]
        for row in v:
            y=row["macro_AP"][m];L=row["lamps"];b=L if m=="A" else 4*L if m=="Full" else 2*L
            if y is not None:xy.append((70+b*14,440-y*390))
        if m=="P":continue # P auxiliary no encoding-budget attribution
        if xy:hh.append('<polyline fill="none" stroke="'+color+'" stroke-width="2" points="'+' '.join(f'{x:.2f},{y:.2f}' for x,y in xy)+'"/>')
        hh.append(f'<text x="{70+100*METHODS.index(m)}" y="480" fill="{color}">{html.escape(m)}</text>')
    hh.extend(['<path d="M70 48 V440 H780" stroke="black" fill="none"/>','<text x="74" y="46">AP 100%</text>','<text x="72" y="458">0</text>','<text x="740" y="458">48</text>','</svg>'])
    (out/"lamp_budget.svg").write_text("\n".join(hh),encoding="utf-8")
    log("score_complete",rows=len(report["rows"]),synthetic=synthetic)

def synthetic(w,out,do_score=True):
    from .method import spec,align_fit,fit_design,calibration_cuts
    import torch
    torch.set_num_threads(2)
    need(not w.exists(),"synthetic workspace must be new")
    w.mkdir(parents=True);(w/"predictions").mkdir();(w/"fit_cache").mkdir()
    dump(w/"code.json",dict(commit="SYNTHETIC_ONLY",files=code_manifest()))
    rr={k:[] for k in ("fit","cal","test")};truth={};frozen={}
    for ci,c in enumerate(CLASSES):
        rng=np.random.default_rng(902510+ci);roles={}
        for role,n in (("fit",10),("cal",6),("test",4)):
            rows=[dict(category=c,object_id=hashlib.sha256(f"synthetic:{c}:{role}:{i}".encode()).hexdigest()[:24],view=0) for i in range(n)]
            rr[role].extend(rows);roles[role]=rows
        native={role:{(l,p):rng.uniform(.02,.2,size=(len(roles[role]),*spec(p))).astype(np.float32)
                      for l in LAMPS for p in PHASES} for role in roles}
        designs={}
        for gk,L,g,lamps in groups():
            des=fit_design(align_fit(native["fit"],lamps),lamps,ci,group_index=g)
            cal,_=accumulate(native["cal"],des);des["cuts"]=calibration_cuts(cal);designs[gk]=des
        frozen[c]=dict(groups=designs)
        arrays=[{} for _ in roles["test"]]
        for idx,r in enumerate(roles["test"]):
            mask=np.zeros((23,23),bool)
            if idx>=2:mask[5:10,8:13]=True
            truth[r["object_id"]]=dict(defect=int(idx>=2),mask=mask.tolist())
            for gk,L,g,lamps in groups():
                pred,diag=predict({k:z[idx] for k,z in native["test"].items() if k[0] in lamps},designs[gk],small=True)
                arrays[idx].update({gk+"-"+k:v for k,v in pred.items()})
                arrays[idx][gk+"-diag"]=np.array([diag[k] for k in DIAG_KEYS],dtype=np.float64)
            arrayfile(w/"predictions"/(r["object_id"]+".npz"),arrays[idx])
    for role,rows in rr.items():dump(w/f"manifest_{role}.json",rows)
    dump(w/"fit_cache"/"frozen.json",dict(classes=frozen,state="SYNTHETIC_ONLY"))
    for r in rr["test"]:
        p=w/"predictions"/(r["object_id"]+".npz")
        dump(p.with_suffix(".json"),dict(sha256=sha(p),fit=sha(w/"fit_cache"/"frozen.json")))
    seal(w,rr["test"],synthetic=True)
    dump(w/"synthetic_truth.json",truth)
    if do_score:score(w,out,synthetic=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("intake","fit","predict","unblind","score","synthetic","synthetic-score"))
    p.add_argument("--workspace",type=Path,required=True)
    p.add_argument("--out",type=Path)
    p.add_argument("--commit");p.add_argument("--previous-blind-intake",type=Path)
    p.add_argument("--gear",type=Path);p.add_argument("--screw",type=Path)
    p.add_argument("--model-code",type=Path);p.add_argument("--weights",type=Path)
    p.add_argument("--synthetic-no-score",action="store_true")
    a=p.parse_args();w=a.workspace.resolve()
    need(not w.is_relative_to(ROOT),"private workspace may not be in repository")
    if a.stage=="synthetic":
        synthetic(w,a.out or w/"aggregate",not a.synthetic_no_score);return
    if a.stage=="synthetic-score":
        score(w,a.out or w/"aggregate",True);return
    if a.stage=="intake":
        from .custody import build
        need(a.gear and a.screw and a.commit,"intake requires archived inputs and verified frozen commit")
        need(not w.exists(),"new private workspace required")
        # Validate code BEFORE custody reads metadata or frames. Keep receipt separate until intake creates w.
        marker=w.parent/(w.name+".code-pending")
        marker.mkdir(exist_ok=True);freeze_code(marker,a.commit)
        need(a.previous_blind_intake,"R4 requires previous pre-unblinding custody")
        build({"gear":a.gear,"screw":a.screw},None,None,w,previous_blind_intake=a.previous_blind_intake)
        dump(w/"code.json",load(marker/"code.json"));manifests(w);log("intake_complete")
    elif a.stage=="fit":
        need(a.model_code and a.weights,"offline model code and weights required");fit(w,a.model_code,a.weights)
    elif a.stage=="predict":
        need(a.model_code and a.weights,"offline model code and weights required");each_prediction(w,a.model_code,a.weights)
    elif a.stage=="unblind":
        need(a.gear and a.screw,"same verified original archives required");unblind(w,{"gear":a.gear,"screw":a.screw})
    elif a.stage=="score":
        need(a.out,"output path required");score(w,a.out)
if __name__=="__main__":main()

