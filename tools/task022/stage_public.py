"""Offline Windows custody, two deliberately separate stages; public RGB then post-seal labels.
Never uses extractall, never extracts test_private or auxiliary members.
"""
import argparse,hashlib,io as bio,json,os,re,time
from pathlib import Path
from datetime import datetime,timezone
from PIL import Image
from . import io,custody
from .design import CLASSES,require
from .predict import verify_class
def utc():return datetime.now(timezone.utc).isoformat()
def wsl_path_digest(p):
    p=p.resolve(strict=True)
    require(os.name=="nt" and p.drive and p.drive[1:]==":","native drive path required")
    return io.digest("/mnt/"+p.drive[0].lower()+p.as_posix()[2:])
def readhash(f,n,h):
    data=f.read(n);require(len(data)==n,"truncated opaque TAR bytes");h.update(data);return data
def skip(f,n,h):
    while n:
        k=min(n,2**20);readhash(f,k,h);n-=k
def num(x):return int(x.strip(b'\0 ') or b'0',8)
def extract(archive,c,stage,root,pin,identity,expected=None):
    start=time.monotonic();size=archive.stat().st_size
    require(archive.is_file() and not archive.is_symlink() and size==pin["size_bytes"] and size%512==0,"archive size")
    folder=root/c/"test_public"/"data"
    if stage=="rgb":
        folder.mkdir(parents=True,exist_ok=False)
        rg=re.compile(rb'^(?:\./)?Eyecandies/'+c.encode()+rb'/test_public/data/([0-9]+)_image_([0-5])\.png$')
    else:
        require(folder.is_dir() and not folder.is_symlink() and set(p.name for p in folder.iterdir())=={f"{s}_image_{i}.png" for s in expected for i in range(6)},"not exact sealed RGB-only folder")
        rg=re.compile(rb'^(?:\./)?Eyecandies/'+c.encode()+rb'/test_public/data/([0-9]+)_(metadata\.yaml|mask\.png|bumps_mask\.png|dents_mask\.png|colors_mask\.png|normals_mask\.png)$')
    namebase=folder.resolve(strict=True);require(namebase.is_relative_to(root),"destination escape")
    rows={};h=hashlib.sha256();bytes_=0
    with archive.open('rb',buffering=1024*1024) as f:
        while True:
            off=f.tell();head=readhash(f,512,h)
            if head==bytes(512):
                require(readhash(f,512,h)==bytes(512),"bad TAR termination")
                skip(f,size-f.tell(),h);break
            require(num(head[148:156])==sum(head[:148])+32*8+sum(head[156:]),"TAR header checksum")
            length=num(head[124:136]);kind=head[156:157];pad=(-length)%512
            require(kind not in (b'x',b'g',b'K',b'L',b'S',b'X') and 0<=length and off+512+length+pad<=size,"unexpected TAR member")
            name=head[:100].split(b'\0',1)[0]
            if head[257:263]==b'ustar\0':
                pre=head[345:500].split(b'\0',1)[0]
                if pre:name=pre+b'/'+name
            m=rg.fullmatch(name)
            if not m:
                # Opaque whole-file hashing only. No interpretation/extraction of skipped members.
                skip(f,length+pad,h);continue
            require(kind in (b'0',b'\0') and 0<length<=64*2**20,"invalid allowed member")
            sid=m[1].decode();role=m[2].decode();row=rows.setdefault(sid,{})
            require(role not in row,"duplicate allowed role")
            if stage=="labels":require(sid in expected and role in custody.SUFFIXES,"unexpected scoring identity or member")
            blob=readhash(f,length,h);skip(f,pad,h)
            if stage=="rgb":
                with Image.open(bio.BytesIO(blob)) as im:
                    require(im.format=="PNG" and im.mode=="RGB" and min(im.size)>=224,"expected RGB PNG")
                    shape=list(im.size);im.verify()
                require("shape" not in row or row["shape"]==shape,"inconsistent light geometry")
                row["shape"]=shape
                out=folder/f"{sid}_image_{role}.png"
            else:
                if role.endswith(".png"):
                    with Image.open(bio.BytesIO(blob)) as im:
                        require(im.format=="PNG" and im.mode=="L" and list(im.size)==expected[sid]["shape"],"unexpected mask geometry/format")
                        im.verify()
                out=folder/f"{sid}_{role}"
            require(out.resolve().is_relative_to(namebase),"unsafe derived output path")
            with out.open("xb") as w:w.write(blob)
            row[role]=hashlib.sha256(blob).hexdigest();bytes_+=length
        require(f.tell()==size and not f.read(1),"TAR source grew")
    require(h.hexdigest()==pin["sha256"] and len(rows)==50 and len(set(map(int,rows)))==50,"pinned archive or canonical identity coverage differs")
    if stage=="rgb":
        for sid,row in rows.items():
            require(set(row)==set(map(str,range(6)))|{"shape"},"incomplete six lights")
            hs=[row[str(i)] for i in range(6)];io.add_identity(identity,hs)
            rows[sid]={"light_sha256":hs,"shape":row["shape"]}
        require({p.name for p in folder.iterdir()}=={f"{s}_image_{i}.png" for s in rows for i in range(6)},"RGB role contaminated")
    else:
        require(set(rows)==set(expected) and all(set(v)==set(custody.SUFFIXES) for v in rows.values()),"scoring payload coverage")
        require({p.name for p in folder.iterdir()}=={f"{s}_image_{i}.png" for s in rows for i in range(6)}|{f"{s}_{suffix}" for s in rows for suffix in custody.SUFFIXES},"scoring folder contaminated")
    print(f"CUSTODY {stage} {c}: {len(rows)} specimens, {bytes_} bytes, {time.monotonic()-start:.2f}s",flush=True)
    return rows,bytes_
def main(argv=None):
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--stage",choices=("rgb","labels"),required=True);a.add_argument("--job",type=Path,required=True);a.add_argument("--source",type=Path,required=True)
    a.add_argument("--prediction-exit",type=Path)
    o=a.parse_args(argv);code=io.frozen();job=o.job.resolve(strict=True);root=(job/"dataset").resolve(strict=True);state=(job/"state").resolve(strict=True);src=o.source.resolve(strict=True)
    fp=io.RESULT/"normal-freeze.json";require(fp.is_file(),"committed formal freeze must precede public RGB")
    blob=io.git("rev-parse","HEAD:results/eyecandies_transfer/normal-freeze.json")
    require(io.git("hash-object",str(fp))==blob,"normal receipt not committed exactly")
    r=io.read(fp);normal=io.read(state/"normal.json");release=io.release(job/"release-binding.json")
    require(r["protocol_commit"]==code and r["normal_sha256"]==io.sha(state/"normal.json") and r["state_id"]==normal["state_id"]==wsl_path_digest(state)
            and normal["dataset_path_digest"]==wsl_path_digest(root) and normal["release_digest"]==io.digest(release),"formal receipt/asset binding")
    require(set(normal["categories"])==set(CLASSES),"formal normal coverage")
    reg=set(normal["identity_fingerprints"]);require(len(reg)==11000,"normal identity registry")
    role="PUBLIC_RGB_ONLY" if o.stage=="rgb" else "SCORING_LABELS_AFTER_ALL_SEALS"
    started=state/("rgb-custody-started.json" if o.stage=="rgb" else "label-custody-started.json");dest=state/("rgb-custody.json" if o.stage=="rgb" else "label-custody.json")
    require(not started.exists() and not dest.exists(),"prior stage attempt: no overwrite")
    base=dict(role=role,code=code,normal_sha256=r["normal_sha256"],state_id=normal["state_id"],dataset_path_digest=normal["dataset_path_digest"],release_digest=normal["release_digest"])
    exp=None
    if o.stage=="rgb":
        require(not (state/"public-prediction").exists() and all({z.name for z in (root/c).iterdir()}=={"train","val"} for c in CLASSES),"must begin public custody from normal-only root")
    else:
        complete=state/"public-prediction"/"complete.json"
        require(o.prediction_exit is not None and o.prediction_exit.is_file(),"independent prediction exit record required")
        exit_=io.read(o.prediction_exit)
        done=io.read(complete);require(exit_.get("exit_code")==0 and exit_.get("complete_sha256")==io.sha(complete) and exit_.get("prediction_process_exited") is True,"prediction role not exited")
        require(done["normal"]==r["normal_sha256"] and done["code"]==code and done["public_items"]==500 and done["actual_query_encodings"]==12000 and set(done["seals"])==set(CLASSES),"all ten complete seals required before label custody")
        rgb=io.read(state/"rgb-custody.json")
        require(rgb["normal_sha256"]==r["normal_sha256"] and rgb["code"]==code and rgb["release_digest"]==normal["release_digest"] and rgb["rgb_count"]==3000 and rgb["label_payloads_extracted"]==0,"RGB custody mismatch")
        exp=rgb["classes"]
        for c in CLASSES:
            p=state/"public-prediction"/c
            require(io.sha(p/"seal.json")==done["seals"][c],"prediction seal digest")
            v=verify_class(p,code,r["normal_sha256"],c)
            require(set(exp[c])=={row["sid"] for row in v["rows"]},"prediction identity mismatch")
            for row in v["rows"]:
                old=exp[c][row["sid"]];require(row["rgb_sha256"]==old["light_sha256"] and row["shape"]==old["shape"],"sealed RGB identity/hash/shape mismatch")
        base.update(complete_prediction_sha256=io.sha(complete),rgb_custody_sha256=io.sha(state/"rgb-custody.json"),prediction_exit_evidence_sha256=io.sha(o.prediction_exit))
    io.marked(started,dict(base,utc=utc()));allrows={};total=0;tt=time.monotonic()
    try:
        for c in CLASSES:
            rows,numbytes=extract(src/(c+".tar"),c,o.stage,root,release["archives"][c],reg,None if exp is None else exp[c]);allrows[c]=rows;total+=numbytes
        require(len(allrows)==10 and sum(len(v) for v in allrows.values())==500,"cohort coverage")
        if o.stage=="rgb":require(len(reg)==11500,"RGB identities not disjoint from normals")
        payload=dict(base,classes=allrows,public_items=500,archive_sha_matches=10,private_payloads_extracted=0,payload_bytes=total,normal_identity_check_count=11000,utc=utc(),elapsed_seconds=round(time.monotonic()-tt,2))
        if o.stage=="rgb":payload.update(rgb_count=3000,label_payloads_extracted=0,exposure="public RGB only, no score-only payload files created")
        else:payload.update(label_member_count=3000,rgb_reextracted=0,exposure="official metadata/masks opened only after verified all-class seals and exited prediction role")
        io.write(dest,payload)
        print(f"CUSTODY_COMPLETE {o.stage} 10 classes / 500 items",flush=True)
    except Exception as e:io.write(state/(o.stage+"-custody-failure.json"),dict(exception=type(e).__name__,reason=str(e)));raise
if __name__=="__main__":main()
