"""Second-process independent verification of formal normal handoff before public custody."""
import argparse,hashlib,json,math,os,sys,time
from pathlib import Path
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def read(p):return json.loads(p.read_text(encoding="utf-8"))
def dig(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def req(ok,msg):
    if not ok:raise ValueError(msg)
def canonical_state_id(p):
    p=p.resolve(strict=True)
    if os.name=='nt':return dig('/mnt/'+p.drive[0].lower()+p.as_posix()[2:])
    return dig(str(p))
def main():
    a=argparse.ArgumentParser()
    for k in ("repo","preliminary","job","out"):a.add_argument("--"+k,type=Path,required=True)
    o=a.parse_args();repo=o.repo.resolve(strict=True);pre=o.preliminary.resolve(strict=True);job=o.job.resolve(strict=True)
    os.environ["CUDA_VISIBLE_DEVICES"]=""
    sys.path.insert(0,str(repo))
    from tools.task022 import io,design as d
    code=io.frozen();state=job/"state";root=job/"dataset";req(not (io.RESULT/"normal-freeze.json").exists(),"formal receipt already committed")
    req(not (state/"public-prediction").exists() and not (state/"score").exists() and not (state/"rgb-custody-started.json").exists() and all({p.name for p in (root/c).iterdir()}=={"train","val"} for c in d.CLASSES),"normal-only root/phase required")
    normal=read(state/"normal.json");receipt=read(state/"normal-freeze-for-commit.json");rel=read(job/"release-binding.json")
    req(receipt["protocol_commit"]==normal["protocol_commit"]==code and receipt["normal_sha256"]==sha(state/"normal.json") and receipt["state_id"]==normal["state_id"]==canonical_state_id(state)
        and normal["dataset_path_digest"]==canonical_state_id(root) and normal["release_digest"]==dig(rel)==io.digest(io.release(job/"release-binding.json")) and receipt["handoff"]["release_digest"]==normal["release_digest"],"handoff path/receipt/release proof")
    req(receipt["normal_role_counts"]==[180,500,500] and normal["public_test_exposure"]=="unknown" and normal["remaining_seconds"]==normal["max_seconds"] and normal["remaining_seconds"]==3600,"normal counts and prospective budget")
    oldfit=pre/"preparatory_fit";co=read(oldfit/"contract.json");fin=read(oldfit/"all-classes-preparatory-summary.json");ex=read(pre/"normal-extraction-summary.json")
    req(receipt["categories"]==fin["classes"] and receipt["handoff"]["no_refit"] and receipt["handoff"]["no_test_payloads_accessed"],"aggregate handoff drift")
    for ar in ex["archives"]:
        q=rel["archives"][ar["category"]];req(q["sha256"]==ar["archive_sha256"] and q["size_bytes"]==ar["archive_bytes"] and q["publisher_sha_or_mirror_byte_equivalence_proven"] is False and q["extraction_verified"],"release snapshot")
    req(sum(q["source"]["kind"]=="fixed_third_party_mirror" for q in rel["archives"].values())==8 and sum(q["size_bytes"] for q in rel["archives"].values())==27185786880,"release provenance")
    reg=set();oldcount=bankcount=0;linked=0
    for c in d.CLASSES:
        old=oldfit/c;dst=state/c;v=read(old/"sealed-preparatory.json");s=read(old/"item-statistics.private.json");newseal=read(dst/"preparatory-source-seal.json");rec=read(dst/"normal-identities.json")
        req(v["contract_digest"]==dig(co) and newseal["preparatory_seal_sha256"]==sha(old/"sealed-preparatory.json") and newseal["source_hashes"]==v["artifacts"],"independent original seal comparison")
        for p,h in v["artifacts"].items():req(sha(old/p)==h,"original artifact drift");oldcount+=1
        req(rec==read(old/"normal-identities.private.json") and normal["categories"][c]=={k:s[k] for k in ("design","gammas","cuts")},"normal scientific drift")
        for role,rows in rec["records"].items():
            req(role in ("train","val") and set(rows)==set(io.members(root,c,role).values()),"normal root identity")
            for hs in rows.values():
                key=dig(sorted(hs));req(key not in reg,"group duplicate");reg.add(key)
        for ph in d.PHASES:
            b="bank/"+ph+".npy";req(sha(dst/b)==v["artifacts"][b],"new bank differs");bankcount+=1;linked+=int(os.path.samefile(old/b,dst/b))
        print("INDEPENDENT",c,flush=True)
    req(oldcount==73 and bankcount==40 and sorted(reg)==normal["identity_fingerprints"] and len(reg)==11000,"cardinalities")
    for p,h in normal["artifacts"].items():
        q=(state/p).resolve(strict=True);req(q.is_relative_to(state.resolve()) and sha(q)==h,"formal artifact SHA independently differs")
    io.healthy(state,normal)
    req(dig(normal["artifacts"])==receipt["handoff"]["artifact_manifest_sha256"],"formal artifact registry")
    result=dict(status="PASS_INDEPENDENT_REAL_FORMAL_NORMAL_HANDOFF_NO_PUBLIC_READ",code=code,normal_sha256=receipt["normal_sha256"],state_id=receipt["state_id"],
                release_digest=normal["release_digest"],formal_receipt_file_sha256=sha(state/"normal-freeze-for-commit.json"),prior_artifacts=oldcount,
                actual_formal_artifacts=len(normal["artifacts"]),normal_bank_headers_verified_in_handoff=bankcount,bank_samefile_links=linked,
                normal_identity_count=len(reg),role_counts=[180,500,500],source_limitations="owner-approved pinned snapshot, not publisher-certified; unknown prior exposure",
                public_payload_reads=0,private_payload_reads=0,cuda_started=False,prospective_prediction_seconds=normal["remaining_seconds"])
    with o.out.open("x",encoding="utf-8",newline="\n") as f:json.dump(result,f,indent=2,sort_keys=True);f.write("\n")
    print(json.dumps(result,indent=2,sort_keys=True))
if __name__=="__main__":main()
