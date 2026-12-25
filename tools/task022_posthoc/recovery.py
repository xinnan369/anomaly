"""Post-hoc scoring ONLY, after independent review of the fixed snapshot correction.
The original TASK-022/1 score, labels and predictions remain unmodified.
"""
import argparse, hashlib, os, re, time
from io import BytesIO
from pathlib import Path
import numpy as np
from PIL import Image
import yaml
from tools.task022 import io, custody, score, statistics as st
from tools.task022.design import CLASSES, METHODS, require, allocations
from tools.task022.predict import verify_class

ORIGINAL="88ae5b1f9ff2eb2aa8b2af595d27284f044b25f7"
PREDICTION_CODE="c3fc7402dfb075713cfcab077b57a4611e453253"
REVIEW="https://github.com/xinnan369/anomaly/pull/72#issuecomment-8057987970"
FAILED=("ChocolateCookie","GummyBear","Lollipop")
GOOD=tuple(c for c in CLASSES if c not in FAILED)
COUNTS={"ChocolateCookie":(25,25),"GummyBear":(26,24),"Lollipop":(34,16)}
SRC=io.RESULT/"formal-run"
LOCK=io.RESULT/"posthoc-binding.json"
EXPECTED_FILES={"tools/task022_posthoc/__init__.py","tools/task022_posthoc/recovery.py",
                "tools/task022_posthoc/test_recovery.py",
                "results/eyecandies_transfer/posthoc-binding.json",
                "results/eyecandies_transfer/posthoc-synthetic-tests.txt",
                "instructions/TASK-022-POSTHOC-SCORING.md"}
KNOWN_SHA={
    "state/normal.json":"7507c90c3a0d3daa4d922ae8ae9947c90bf93b38dcf1908df1b01434eb504344",
    "state/public-prediction/complete.json":"d6230e6a4b82a715fb2dd91cf25626483995062447d88d3fa45d65dd86defcc9",
    "archive-audit.json":"be3f475cbdb116a298145c3740f748ccd81f9a58c42b9aa038965f1523e6412d",
    "state/rgb-custody.json":"60061a36a460eeb2a54a10be2ef676704414ae819f16732589660817e021d397",
    "state/label-custody.json":"7b9f77192f1da97ae940082600f91518b37a31d3034f764b2759cfadbce38830",
    "state/score/summary.json":"1f4685fed1a92c259c7b2c678c0468fdbb4379fb497cbb48fd7ee34ecb06d04d",
    "prediction-process-exit.json":"7682929cec89815b7e6fa848410b2ae08866a38448074222b3f77bc7939be8b9",
    "score-exit-recovery-verified.json":"a0d4f036b51be4c2626e50c5f0afe7edcf4fbbd61a7b5b425ae76ef60e7a38af"}
EXTRA_FILES=("release-binding.json","failed-mask-custody-diagnostic.json","independent-sealed-score-audit.json",
             "independent-normal-handoff.json","label-custody-exit.json","archive-audit-exit-recovered.json",
             "score.stdout","post-prediction-controller-v3-result.json",
             "state/rgb-custody-started.json","state/label-custody-started.json",
             "state/public-prediction/attempt.json")
RELEASE="df7208b596c4f362bc8cb1ed56cfa6a784387599799529326868cadd94691737"
NORMAL_RECEIPT="2841a7c5fc3d789e644d578b69bacf313ecc6d9497a3ec9f1f418d82141397b6"

def old_score_names():
    return {"summary.json"}|{c+suffix for c in GOOD for suffix in ("-started.json","-sealed.json",".json",".npz")}|{c+suffix for c in FAILED for suffix in ("-started.json","-failed.json")}

def expected_diagnostic(c):
    n,a=COUNTS[c];cc=c=="ChocolateCookie"
    return dict(inspected_objects=50,normal_objects=n,abnormal_objects=a,union_mismatch_objects=2 if cc else 0,
        normal_nonempty_combined_objects=0,normal_nonempty_union_objects=0,combined_only_foreground_pixels=1354 if cc else 0,
        component_union_only_foreground_pixels=0,combined_empty_abnormal_objects=0,disagreed_normal_objects=0,
        disagreed_abnormal_objects=2 if cc else 0,
        original_frozen_failure="OFFICIAL_LABEL_OR_MASK_UNION_MISMATCH" if cc else "OFFICIAL_METADATA_COUNTS_NOT_25_25")

def snapshot_lock(job):
    """Only frozen metadata, receipts and old score bytes; no prediction arrays/labels/RGB."""
    state=job/"state";old=state/"score";complete=io.read(state/"public-prediction/complete.json")
    for p,h in KNOWN_SHA.items(): require(io.sha(job/p)==h,"old published receipt changed: "+p)
    require(io.sha(io.RESULT/"normal-freeze.json")==NORMAL_RECEIPT,"normal receipt changed")
    require(io.digest(io.release(job/"release-binding.json"))==RELEASE,"release changed")
    require(set(p.name for p in old.iterdir())==old_score_names(),"old score directory differs")
    require(complete["public_items"]==500 and complete["actual_query_encodings"]==12000 and complete["code"]==PREDICTION_CODE and complete["normal"]==KNOWN_SHA["state/normal.json"],"original prediction binding")
    require(set(complete["seals"])==set(CLASSES),"missing original seals")
    rgb=io.read(state/"rgb-custody.json");labels=io.read(state/"label-custody.json")
    old_summary=io.read(old/"summary.json")
    require(old_summary["status"]=="PARTIAL" and old_summary["main"] is None
            and tuple(old_summary["covered_classes"])==GOOD and set(old_summary["failures"])==set(FAILED),
            "original PARTIAL summary changed")
    diag=io.read(job/"failed-mask-custody-diagnostic.json")
    require(diag==io.read(SRC/"failed-mask-custody-diagnostic.json") and diag["classes"]=={c:expected_diagnostic(c) for c in FAILED},"original diagnostic mismatch")
    require(io.read(job/"independent-sealed-score-audit.json")==io.read(SRC/"independent-score-audit.json"),"original score audit mismatch")
    require(io.read(job/"archive-audit.json")==io.read(SRC/"archive-audit.json"),"original prediction audit mismatch")
    require(io.read(job/"release-binding.json")==io.read(SRC/"release-binding.json"),"original release receipt mismatch")
    allfiles={p:io.sha(job/p) for p in (*KNOWN_SHA,*EXTRA_FILES)}
    allfiles.update({"state/score/"+p:io.sha(old/p) for p in sorted(old_score_names())})
    identities={}
    for c in CLASSES:
        prefix="state/public-prediction/"+c
        p=job/prefix/"seal.json"; require(io.sha(p)==complete["seals"][c],"seal changed")
        allfiles[prefix+"/seal.json"]=io.sha(p)
        allfiles[prefix+"/started.json"]=io.sha(job/prefix/"started.json")
        seal=io.read(p)
        ids=[r["sid"] for r in seal["rows"]]
        require(len(ids)==len(set(ids))==50 and set(ids)==set(rgb["classes"][c])==set(labels["classes"][c]),"class identity/custody mismatch")
        if c in FAILED:
            identities[c]=dict(count=50,ordered_seal_rows_sha256=io.digest(seal["rows"]),
                ordered_ids_sha256=io.digest(ids),rgb_custody_entries_sha256=io.digest(rgb["classes"][c]),
                label_member_hashes_sha256=io.digest(labels["classes"][c]),label_members=300,
                source_archive_sha256=io.release(job/"release-binding.json")["archives"][c]["sha256"])
        else:
            q=io.read(old/(c+"-sealed.json"));require(q["out"]==allfiles["state/score/"+c+".json"] and q["draws"]==allfiles["state/score/"+c+".npz"] and q["prediction"]==complete["seals"][c],"old score seal mismatch")
    return dict(original_commit=ORIGINAL,original_prediction_code=PREDICTION_CODE,review=REVIEW,
        release_digest=RELEASE,normal_commit_receipt_sha256=NORMAL_RECEIPT,old_files_sha256=allfiles,
        failed_class_identity_and_byte_manifest=identities,expected_diagnostic={c:expected_diagnostic(c) for c in FAILED},
        old_scored_classes=list(GOOD),original_status="PARTIAL",data_payload_reads=0,
        version="TASK-022/1-posthoc-1",source_limitations="Fixed locally authorized snapshot, eight mirror byte identities not author-certified; post-hoc, not a new blind test.")

def gate_code(approved):
    require(re.fullmatch("[0-9a-f]{40}",approved) and io.git("rev-parse","HEAD")==approved
            and io.git("rev-parse",approved+"^")==ORIGINAL,"new reviewed commit/parent mismatch")
    require(set(io.git("diff","--name-only",ORIGINAL,approved).splitlines())==EXPECTED_FILES,"post-hoc commit scope mismatch")
    require(io.frozen()==PREDICTION_CODE,"original protected tree changed")
    return approved

def mask_audit(y,source,union):
    require(type(y) in (bool,int) and y in (0,1),"nonbinary official metadata.anomalous")
    require(source.dtype==union.dtype==bool and source.shape==union.shape,"mask geometry")
    err=not np.array_equal(source,union)
    return dict(inspected_objects=1,normal_objects=int(y==0),abnormal_objects=int(y==1),
        union_mismatch_objects=int(err),normal_nonempty_combined_objects=int(y==0 and source.any()),
        normal_nonempty_union_objects=int(y==0 and union.any()),
        combined_only_foreground_pixels=int((source&~union).sum()),component_union_only_foreground_pixels=int((union&~source).sum()),
        combined_empty_abnormal_objects=int(y==1 and not source.any()),disagreed_normal_objects=int(err and y==0),
        disagreed_abnormal_objects=int(err and y==1))

def audit_class(c,rows):
    require(c in FAILED and len(rows)==50,"post-hoc scope/cohort")
    keys=set(expected_diagnostic(c))-{"original_frozen_failure"}
    require(all(set(x)==keys for x in rows),"audit missing or extra fields")
    result={k:sum(x[k] for x in rows) for k in sorted(keys)}
    expected=expected_diagnostic(c)
    result["original_frozen_failure"]=expected["original_frozen_failure"]
    require(result==expected,"unexpected official label/mask deviation; post-hoc recovery blocked")
    return result

def read_label(root,c,sid,shape,expected):
    """Exactly original PNG/metadata parser and mask resize, except defer the union gate to audit_class."""
    folder=io.rawdir(root,c,"test_public")
    require(sid.isascii() and sid.isdigit() and set(expected)==set(custody.SUFFIXES),"identity")
    p=io.below(folder,sid+"_metadata.yaml");meta=yaml.safe_load(io.verified_bytes(p,expected["metadata.yaml"]).decode("utf-8"))
    y=meta["anomalous"]
    require(type(y) in (bool,int) and y in (0,1),"nonbinary official metadata.anomalous")
    source=score.mask_image(io.below(folder,sid+"_mask.png"),shape,expected["mask.png"]);union=np.zeros_like(source)
    for k in ("bumps","dents","colors","normals"):
        union |=score.mask_image(io.below(folder,sid+"_"+k+"_mask.png"),shape,expected[k+"_mask.png"])
    qa=mask_audit(y,source,union)
    ids,area=st.regions(source)
    small=Image.fromarray(ids.astype(np.int32)).resize((224,224),Image.Resampling.NEAREST)
    retained=np.unique(small);retained=retained[retained!=0]
    m=np.asarray(Image.fromarray(source.astype(np.uint8)).resize((224,224),Image.Resampling.NEAREST))>0
    require(np.array_equal(np.asarray(small)!=0,m),"mask nearest-neighbor disagreement")
    _,resized=st.regions(m);gone=np.setdiff1d(np.arange(1,len(area)+1),retained)
    stat=dict(raw_regions=len(area),evaluation_regions=len(resized),raw_tiny=int((area<196).sum()),
        eval_tiny=int((resized<196).sum()),vanished=len(gone),vanished_raw_tiny=int((area[gone-1]<196).sum()),
        raw_foreground=int(source.sum()),evaluation_foreground=int(m.sum()),empty_native=not bool(source.any()),
        empty_evaluation=not bool(m.any()))
    return int(y),m,stat,qa

def label_preflight(root,c,seal,label_manifest):
    require(c in FAILED and len(seal["rows"])==len(label_manifest)==50 and {row["sid"] for row in seal["rows"]}==set(label_manifest),"preflight identity")
    rr=[read_label(root,c,r["sid"],r["shape"],label_manifest[r["sid"]]) for r in seal["rows"]]
    audit=audit_class(c,[v[3] for v in rr])
    return [v[:3] for v in rr],audit

def score_frozen_maps(state,c,normal,seal,ss):
    """Same scoring body as original score.score_class after its 25/25 gate."""
    require(c in FAILED and len(ss)==50,"post-hoc score scope")
    folder=state/"public-prediction"/c;rows=seal["rows"]; des=normal["categories"][c]["design"]
    y=np.array([i for i,_,_ in ss]); m=np.stack([m for _,m,_ in ss])
    cohort={"normal":int((y==0).sum()),"abnormal":int(y.sum()),"empty_abnormal_masks":int((~m.any((1,2))&(y==1)).sum())}
    cohort["mask_sums"]={k:sum(z[k] for _,_,z in ss) for k in ss[0][2]}
    require((cohort["normal"],cohort["abnormal"])==COUNTS[c] and not m[y==0].any(),"post-hoc cohort gate")
    w=st.bootstrap(c,y);obs={}; draw={};directions=[]; header=allocations(des)
    for name in seal["sealed_names"]:
        x=score.readmaps(folder,rows,name)
        if name in METHODS:
            obs[name],draw[name]=st.metrics(x,m,y,normal["categories"][c]["cuts"][name],w)
        else:
            directions.append(dict(candidate=name,allocation=[list(k) for k in header[name]],
                     ap=st.direct_ap(x,m),pixel_mse=float(np.mean([r["diagnostics"]["pixel_mse"][name] for r in rows]))))
        if name in METHODS:
            u=np.array([r["diagnostics"]["pixel_mse"][name] for r in rows])
            draw["mse_"+name]=w@u/len(rows)
    for k in ("expected_C","expected_R"):
        draw[k]=w@np.array([r["diagnostics"][k] for r in rows])/len(rows)
    require(obs["A6"]["fixed"]["alarm_areas"]==obs["P12"]["fixed"]["alarm_areas"],"per-object A6/P12 area")
    return dict(category=c,cohort=cohort,methods=obs,directions=directions,
                query_equivalent={"A6":6,"B12":12,"P12":12,"C12":12,"R12":12,"B24":24},
                actual_test_encodings=seal["actual_query_encodings"],normal_expected_Q={"C":des["expected_C"],"R":des["expected_R"]},
                F24_node_MSE={m:float(np.mean([r["diagnostics"]["node_mse_to_f64_F24"][m] for r in rows])) for m in ("B12","B24","C12","R12")},
                observed_pixel_MSE_to_B24={m:float(draw["mse_"+m][0]) for m in METHODS}),draw

def load_old(state,lock):
    old=state/"score";out={};draw={}
    for c in GOOD:
        p=old/(c+".json");q=old/(c+".npz");s=io.read(old/(c+"-sealed.json"))
        require(io.sha(p)==s["out"]==lock["old_files_sha256"]["state/score/"+c+".json"] and io.sha(q)==s["draws"]==lock["old_files_sha256"]["state/score/"+c+".npz"],"old score bytes changed")
        rr=io.read(p)
        require(rr["category"]==c and rr["cohort"]["normal"]==rr["cohort"]["abnormal"]==25 and set(rr["methods"])==set(METHODS),"old scored class")
        out[c]=rr
        with np.load(q,allow_pickle=False) as z: draw[c]={k:z[k] for k in z.files}
        require(all(v.shape==(10001,) for v in draw[c].values()) and set(draw[c])==set(METHODS)|{"mse_"+m for m in METHODS}|{"expected_C","expected_R"},"old draws")
    require(score.publishable_rows(out)==io.read(old/"summary.json")["aggregate_metrics"],"old aggregate mismatch")
    return out,draw

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--job",type=Path,required=True)
    p.add_argument("--prepare-binding",action="store_true")
    p.add_argument("--approved-commit")
    o=p.parse_args(argv);job=o.job.resolve(strict=True)
    root,state=io.workspace(job/"dataset",job/"state")
    if o.prepare_binding:
        require(o.approved_commit is None and io.git("rev-parse","HEAD")==ORIGINAL,"binding before post-hoc data access only")
        io.write(LOCK,snapshot_lock(job));print("PRE-DATA METADATA BINDING ONLY");return
    require(os.environ.get("CUDA_VISIBLE_DEVICES")=="","CPU-only recovery")
    require(o.approved_commit is not None,"independent reviewed commit required")
    code=gate_code(o.approved_commit)
    dest=state/"score-posthoc-1"
    require(not dest.exists(),"post-hoc attempt already exists: no repeat or reset")
    lock=io.read(LOCK)
    require(snapshot_lock(job)==lock,"frozen metadata, receipts or old scores changed")
    normal,r=io.normal_guard(state,PREDICTION_CODE)
    complete=io.read(state/"public-prediction/complete.json")
    require(normal["dataset_path_digest"]==io.state_id(root) and normal["release_digest"]==RELEASE and io.state_id(state)==r["state_id"] and complete["code"]==PREDICTION_CODE and complete["normal"]==r["normal_sha256"],"original path/release/normal binding")
    out,draw=load_old(state,lock)
    dest.mkdir(exist_ok=False)
    start=time.monotonic()
    io.marked(dest/"attempt.json",dict(approved_commit=code,prediction_code=PREDICTION_CODE,binding_sha256=io.sha(LOCK),review=REVIEW,scope=list(FAILED),old_scores_reused=list(GOOD),new_GPU_encodings=0))
    # All ten byte seals verified before any official label is decoded.
    sealed={}
    for c in CLASSES:
        d=state/"public-prediction"/c
        require(io.sha(d/"seal.json")==complete["seals"][c],"original seal changed")
        sealed[c]=verify_class(d,PREDICTION_CODE,r["normal_sha256"],c)
    labels=custody.label_guard(root,state,normal,r,PREDICTION_CODE,complete,sealed)
    io.write(dest/"all-prediction-byte-seals-verified.json",dict(classes=10,objects=500,complete_sha256=io.sha(state/"public-prediction/complete.json"),label_custody_sha256=io.sha(state/"label-custody.json"),read_prediction_arrays=0))
    print("ALL ORIGINAL PREDICTION BYTE SEALS VERIFIED; PREFLIGHT THREE LABEL CLASSES",flush=True)
    failures={};eligible={};audits={}
    # Verify all expected label bytes/actual strata and exceptions before opening any map array.
    for c in FAILED:
        io.marked(dest/(c+"-started.json"),dict(code=code,prediction=complete["seals"][c],original_failure_sha256=lock["old_files_sha256"]["state/score/"+c+"-failed.json"]))
        try:
            ss,audit=label_preflight(root,c,sealed[c],labels["classes"][c])
            io.write(dest/(c+"-preflight.json"),audit);eligible[c]=ss;audits[c]=audit
            print("LABEL PREFLIGHT PASS",c,flush=True)
        except (ValueError,TypeError,KeyError,OSError) as exc:
            failures[c]=type(exc).__name__+": "+str(exc)
            io.write(dest/(c+"-failed.json"),dict(stage="label_preflight",reason=failures[c]))
            print("LABEL PREFLIGHT BLOCKED",c,flush=True)
    for c in FAILED:
        if c not in eligible:continue
        try:
            # Preserves exact original scoring implementation, thresholds, draws, and methods.
            ans,ww=score_frozen_maps(state,c,normal,sealed[c],eligible[c])
            io.write(dest/(c+".json"),ans)
            with (dest/(c+".npz")).open("xb") as f:
                np.savez(f,**ww);f.flush();os.fsync(f.fileno())
            io.write(dest/(c+"-sealed.json"),dict(prediction=complete["seals"][c],out=io.sha(dest/(c+".json")),draws=io.sha(dest/(c+".npz")),preflight=io.sha(dest/(c+"-preflight.json")),code=code))
            out[c]=ans;draw[c]=ww;print("POSTHOC SCORED",c,flush=True)
        except (ValueError,TypeError,KeyError,OSError) as exc:
            failures[c]=type(exc).__name__+": "+str(exc)
            io.write(dest/(c+"-failed.json"),dict(stage="score",reason=failures[c]))
            print("POSTHOC FAILED",c,flush=True)
    require(snapshot_lock(job)==lock,"old score/custody bytes changed during recovery")
    # Rehash original map payloads after scoring, proving no archived prediction mutation.
    for c in CLASSES:
        verify_class(state/"public-prediction"/c,PREDICTION_CODE,r["normal_sha256"],c)
    io.write(dest/"original-payloads-reverified.json",dict(predictions=500,classes=10,original_score_file_hashes_unchanged=True,
        completion_sha256=lock["old_files_sha256"]["state/public-prediction/complete.json"]))
    out={c:out[c] for c in CLASSES if c in out};draw={c:draw[c] for c in CLASSES if c in draw}
    main=st.summary(draw) if len(draw)==10 else None
    count=dict(normal=sum(v["cohort"]["normal"] for v in out.values()),abnormal=sum(v["cohort"]["abnormal"] for v in out.values()))
    if main:require(count==dict(normal=260,abnormal=240),"unexpected complete cohort")
    status="POSTHOC_COMPLETE" if main and not failures else "PARTIAL"
    if main and any(v["aupro"]["status"]!="OK" for rr in out.values() for v in rr["methods"].values()):
        status="POSTHOC_PARTIAL_REGIONAL_ENDPOINT"
    if main and any(main["contrasts_pp"][k]["gate"]=="INCONCLUSIVE" for k in ("C12-B12","C12-B24")):
        status="POSTHOC_INCONCLUSIVE_PRIMARY"
    summary=dict(status=status,original_status="PARTIAL",code=code,prediction_code=PREDICTION_CODE,binding_sha256=io.sha(LOCK),
        source_limitations=lock["source_limitations"],public_test_exposure=normal["public_test_exposure"],review=REVIEW,
        original_scored_classes=list(GOOD),posthoc_scored_classes=[c for c in FAILED if c in out],covered_classes=list(out),
        original_failure_classes=list(FAILED),failures=failures,posthoc_label_audit=audits,cohort=count,actual_original_predictions=500,
        actual_original_encodings=12000,new_encodings=0,main=main,aggregate_metrics=score.publishable_rows(out),
        score_version=lock["version"],scope="Post-hoc on the same seen frozen snapshot, NOT new blind or real-industrial validation.",
        omitted="No per-object IDs, data, prediction maps or bootstrap individual rows published.",duration_seconds=time.monotonic()-start)
    io.write(dest/"summary.json",summary)
    print(status,len(out),"/ 10",flush=True)
if __name__=="__main__":main()
