"""Owner-approved normal-only formal handoff for TASK-022 revision; never reads public RGB or labels."""
import argparse, shutil, time, os, json
from pathlib import Path
import numpy as np
from . import io,design as d
from .normal import BANK_BYTES
from .design import require
AUTH="instructions/TASK-022-FORMAL-AUTHORIZATION.md"
OLD="7bb7b45beeed80689a6a74751a0d9d2b4564d903"
MIRROR="c0195f89b43f3e1ddb73633619920606f5d63759"
def main(argv=None):
    a=argparse.ArgumentParser(description=__doc__)
    for x in ("preliminary","job"):a.add_argument("--"+x,type=Path,required=True)
    a.add_argument("--prediction-seconds",type=float,required=True)
    o=a.parse_args(argv);code=io.frozen();require(code!=OLD,"approved revision not frozen")
    pre=o.preliminary.resolve(strict=True);job=o.job.resolve(strict=True);root,state=io.workspace(job/"dataset",job/"state")
    require(not state.exists() and not (job/"release-binding.json").exists() and not (io.RESULT/"normal-freeze.json").exists(),"formal attempt or receipt already exists")
    require(o.prediction_seconds>=1800 and shutil.disk_usage(job).free>25*2**30,"insufficient formal capacity")
    auth=io.ROOT/AUTH;require(auth.is_file(),"authorization record absent")
    fit=pre/"preparatory_fit";co=io.read(fit/"contract.json");final=io.read(fit/"all-classes-preparatory-summary.json")
    ex=io.read(pre/"normal-extraction-summary.json");rb=io.read(pre/"native-normal-readback-summary.json")
    new=io.read(job/"normal-root-preparation.json")
    require(new["status"]=="PASS_FRESH_FORMAL_ROOT_NORMAL_ONLY_NOT_FROZEN" and new["normal_images"]==66000 and new["normal_specimens"]==11000 and new["samefile_hardlinks_verified"]==66000
            and new["source_extraction_sha"]==io.sha(pre/"normal-extraction-summary.json")==co["extraction_sha256"] and new["native_readback_sha"]==io.sha(pre/"native-normal-readback-summary.json")
            and new["private_manifests_digest"]==rb["private_manifests_digest"]==co["private_manifests_digest"] and new["public_payload_reads"]==new["private_payload_reads"]==0,"normal root evidence mismatch")
    require(final["status"]=="PASS_PREPARATORY_NORMAL_ONLY_NOT_FORMAL_FREEZE" and final["contract"]==co and co["protocol_commit"]==OLD
            and co["formal_public_test_authorized"] is False and final["counts"]==[180,500,500] and final["test_specimens_opened"]==0,"wrong preparatory state")
    require({p.name for p in root.iterdir()}==set(d.CLASSES) and all({p.name for p in (root/k).iterdir()}=={"train","val"} for k in d.CLASSES),"root must be normal-only before freeze")
    meta=io.read(io.RESULT/"asset-metadata.json");official={z["archive"].removesuffix(".tar"):z["viewer"].split("?")[0] for z in meta["files"]}
    archives={}
    for q in ex["archives"]:
        k=q["category"];mirror="mirror" in q["comparison"]
        source=dict(kind="fixed_third_party_mirror",repository="https://huggingface.co/datasets/myzhaozzz/Eyecandies",revision=MIRROR,archive=k+".tar") if mirror else dict(kind="previous_independent_copy_from_author_official_source",viewer=official[k])
        archives[k]=dict(source=source,size_bytes=q["archive_bytes"],sha256=q["archive_sha256"],extraction_verified=True,
                         extraction_verified_scope="normal RGB extraction/readback and fresh normal hardlink custody verified; public RGB and labels are separately gated after committed normal freeze",
                         publisher_sha_or_mirror_byte_equivalence_proven=False)
    require(set(archives)==set(d.CLASSES) and sum(x["size_bytes"] for x in archives.values())==27185786880
            and sum(x["source"]["kind"]=="fixed_third_party_mirror" for x in archives.values())==8,"asset snapshot changed")
    release=dict(dataset="Eyecandies",version="owner-approved exact content-addressed archive snapshot: eight pinned mirror objects + two independently acquired author-source copies",
          rights_record="Author project/download page invites research use and citation. Owner 2026-12-25 12:27:13 Asia/Shanghai approved this fixed-source non-redistributive scientific exception; no separate general dataset license or publisher verification is asserted.",
          integrity_record=dict(authorization_sha256=io.sha(auth),previous_extraction_sha256=co["extraction_sha256"],normal_root_sha256=io.sha(job/"normal-root-preparation.json"),
                                independent_normal_readback_sha256=new["native_readback_sha"],source_limitations="eight mirrored files not independently shown byte equal to author originals; labels exposure unknown; no new transfer, publisher/digital-signature claim absent"),
          public_test_exposure="unknown",archives=archives)
    state.mkdir(exist_ok=False);io.write(job/"release-binding.json",release);io.release(job/"release-binding.json")
    io.write(state/"normal-started.json",dict(status="AUTHORIZED_HANDOFF_NO_RETRAIN",protocol=code,release=io.digest(release),state_id=io.state_id(state),authorization_sha256=io.sha(auth)))
    categories={};raw_export={};aggregate={};arts={};registry=set();previous=0;linked=0;copied=0;start=time.monotonic()
    try:
        for c in d.CLASSES:
            old=fit/c;seal=io.read(old/"sealed-preparatory.json");require(seal["contract_digest"]==io.digest(co) and seal["public_summary"]==final["classes"][c],"normal seal binding")
            for p,h in seal["artifacts"].items():require(io.sha(io.below(old,*Path(p).parts))==h,"prior sealed artifact changed");previous+=1
            m=io.read(pre/(c+".normal-private.json"));rec=io.read(old/"normal-identities.private.json");s=io.read(old/"item-statistics.private.json")
            expect={r:{v["id"]:[v["lights"][str(i)] for i in range(6)] for v in m["rows"][r].values()} for r in ("train","val")}
            require(rec["records"]==expect and io.members(root,c,"train")=={int(k):v["id"] for k,v in m["rows"]["train"].items()}
                    and io.members(root,c,"val")=={int(k):v["id"] for k,v in m["rows"]["val"].items()},"normal identity or formal root membership")
            for rows in expect.values():
                for hs in rows.values():io.add_identity(registry,hs)
            sel=d.split(c,list(map(int,m["rows"]["train"])),list(map(int,m["rows"]["val"])))
            pick={k:[m["rows"]["train" if k=="reference" else "val"][str(i)]["id"] for i in v] for k,v in sel.items()}
            require(pick==rec["roles"] and [len(pick[k]) for k in ("reference","calibration","development")]==[18,50,50],"normal split changed")
            require(all(s[k]==final["classes"][c][k] for k in ("design","gammas","cuts")),"normal fit parameters changed")
            for v in d.METHODS:require(sorted(s["calibration_item_p99"][v])[47]==s["cuts"][v],"threshold")
            require(s["calibration_alarm_pixels"]["A6"]==s["calibration_alarm_pixels"]["P12"] and s["development_alarm_pixels"]["A6"]==s["development_alarm_pixels"]["P12"],"P12 area")
            cd=state/c;(cd/"bank").mkdir(parents=True,exist_ok=False)
            for phase,(h,w) in zip(d.PHASES,((32,32),(32,31),(31,32),(31,31)),strict=True):
                src=old/"bank"/(phase+".npy");dest=cd/"bank"/src.name
                z=np.load(src,mmap_mode="r",allow_pickle=False);require(z.shape==(18,6,h,w,768) and z.dtype==np.float16,"bank shape");del z
                # Same-volume link only to previously sealed normal bank; prediction uses read-only mmap.
                try:os.link(src,dest);require(os.path.samefile(src,dest),"bank link mismatch");linked+=1
                except OSError:
                    require(not dest.exists(),"partial link");shutil.copyfile(src,dest);copied+=1
                hsh=io.sha(dest);require(hsh==seal["artifacts"]["bank/"+src.name],"bank migration SHA")
                arts[f"{c}/bank/{src.name}"]=hsh
            p=cd/"normal-identities.json";io.write(p,rec);arts[f"{c}/{p.name}"]=io.sha(p)
            p=cd/"preparatory-source-seal.json";io.write(p,dict(preparatory_seal_sha256=io.sha(old/"sealed-preparatory.json"),source_hashes=seal["artifacts"],verified_artifacts=len(seal["artifacts"]),original_failure_preserved=(old/"failure-preparatory.json").is_file()))
            arts[f"{c}/{p.name}"]=io.sha(p)
            categories[c]=dict(design=s["design"],gammas=s["gammas"],cuts=s["cuts"])
            raw_export[c]=s;aggregate[c]=final["classes"][c]
            print(f"HANDOFF {c} verified normal bank and parameters",flush=True)
        require(len(registry)==11000 and previous==73 and linked+copied==40,"handoff cardinalities")
        p=state/"normal-item-statistics.json";io.write(p,raw_export);arts[p.name]=io.sha(p)
        probe=io.read(fit/"normal-resource-probe.json");require("PREPARATORY" in probe["status"],"normal resource")
        p=state/"resource-probe.json";io.write(p,dict(source_normal_probe=probe,classification="verified original normal resource measurements, time budget set prospectively for this separate formal run",
             prediction_time_budget_seconds=o.prediction_seconds,normal_bank_reuse=True,
             gpu_initialization="actual pending at formal prediction launch; no test timing claim"));arts[p.name]=io.sha(p)
        p=state/"normal-source-handoff.json";io.write(p,dict(scope="owner-approved source-limited formal handoff",source_contract_sha256=io.sha(fit/"contract.json"),
               existing_seals_verified=previous,banks_linked=linked,banks_copied=copied,normal_root_preparation_sha256=io.sha(job/"normal-root-preparation.json"),authorization_sha256=io.sha(auth),
               no_refit=True,no_test_payloads_accessed=True));arts[p.name]=io.sha(p)
        normal=dict(protocol_commit=code,state_id=io.state_id(state),release_digest=io.digest(release),
                    dataset_path_digest=io.state_id(root),public_test_exposure=release["public_test_exposure"],
                    artifacts=arts,categories=categories,identity_fingerprints=sorted(registry),
                    max_seconds=o.prediction_seconds,remaining_seconds=o.prediction_seconds)
        io.write(state/"normal.json",normal)
        io.healthy(state,normal)
        receipt=dict(protocol_commit=code,state_id=io.state_id(state),normal_sha256=io.sha(state/"normal.json"),
                     normal_role_counts=[180,500,500],categories=aggregate,resource_probe=io.read(state/"resource-probe.json"),
                     versions=probe["packages"],handoff=dict(authorization_sha256=io.sha(auth),release_digest=io.digest(release),
                         source_old_protocol=OLD,verified_original_artifacts=73,banks=40,normal_identities=11000,
                         source_limitations="owner-approved pinned mirror/source snapshot, not publisher byte identity",
                         no_refit=True,no_test_payloads_accessed=True,artifact_manifest_sha256=io.digest(arts)))
        io.write(state/"normal-freeze-for-commit.json",receipt)
        print(f"NORMAL_HANDOFF_VERIFIED {len(categories)}/10 in {time.monotonic()-start:.1f}s; independent audit and COMMIT BEFORE PUBLIC RGB",flush=True)
    except Exception as e:io.write(state/"normal-handoff-failure.json",dict(exception=type(e).__name__,reason=str(e)));raise
if __name__=="__main__":main()
