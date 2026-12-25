"""Normal-only extraction/custody for TASK-022. Raw tar bytes may be hashed; never read a non-RGB member as data."""
import argparse, hashlib, io, json, os, re, shutil, time
from datetime import datetime, timezone
from pathlib import Path

CLASSES=('CandyCane','ChocolateCookie','ChocolatePraline','Confetto','GummyBear','HazelnutTruffle','LicoriceSandwich','Lollipop','Marshmallow','PeppermintCandy')
def require(b,msg):
    if not b: raise ValueError(msg)
def fmt(field):
    return int(field.strip(b'\0 ') or b'0',8)
def sha(b): return hashlib.sha256(b).hexdigest()
def jd(x): return sha(json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode())
def write(path,obj):
    with path.open('x',encoding='utf-8',newline='\n') as f:
        json.dump(obj,f,indent=2,sort_keys=True,ensure_ascii=False,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
def utc(): return datetime.now(timezone.utc).isoformat()
def hash_read(f,n,h):
    b=f.read(n);require(len(b)==n,'truncated raw TAR');h.update(b);return b
def skip(f,n,h):
    # Raw archive-integrity hashing only; do not interpret or extract skipped payloads.
    while n:
        m=min(n,2**20);hash_read(f,m,h);n-=m
def friendly(root,child):
    p=root/child
    require(p.resolve().is_relative_to(root),'unsafe path');return p
def extract(src,c,dst,pin,registry):
    from PIL import Image
    t=time.monotonic();size=src.stat().st_size
    require(src.is_file() and not src.is_symlink() and size==pin['bytes'] and size%512==0,'archive size/type mismatch')
    matcher=re.compile(rb'^(?:\./)?Eyecandies/'+c.encode('ascii')+rb'/(train|val)/data/([0-9]+)_image_([0-5])\.png$')
    rows={'train':{},'val':{}}; h=hashlib.sha256();total=0; members=0
    for role in rows: (dst/c/role/'data').mkdir(parents=True,exist_ok=False)
    with src.open('rb',buffering=1024*1024) as f:
        while True:
            off=f.tell();hd=hash_read(f,512,h)
            if hd==bytes(512):
                require(hash_read(f,512,h)==bytes(512),'bad TAR termination')
                skip(f,size-f.tell(),h);break
            require(fmt(hd[148:156])==sum(hd[:148])+32*8+sum(hd[156:]),'TAR header checksum mismatch')
            length=fmt(hd[124:136]);kind=hd[156:157]
            require(kind not in (b'x',b'g',b'K',b'L',b'S',b'X'),'unexpected extension')
            name=hd[:100].split(b'\0',1)[0]
            if hd[257:263]==b'ustar\0':
                pre=hd[345:500].split(b'\0',1)[0]
                if pre:name=pre+b'/'+name
            pad=(-length)%512
            require(0<=length and off+512+length+pad<=size,'invalid member range')
            m=matcher.fullmatch(name)
            if not m:
                skip(f,length+pad,h);continue
            require(kind in (b'0',b'\0') and 0<length<=64*2**20,'unexpected normal RGB type/size')
            role=m[1].decode();sid=m[2].decode();light=int(m[3])
            row=rows[role].setdefault(int(sid),{'id':sid,'lights':{}})
            require(row['id']==sid and light not in row['lights'],'duplicate canonical ID or light')
            blob=hash_read(f,length,h);skip(f,pad,h)
            with Image.open(io.BytesIO(blob)) as im:
                require(im.format=='PNG' and im.mode=='RGB' and min(im.size)>=224,'not expected RGB PNG')
                dims=im.size;im.verify()
            require(not row['lights'] or tuple(row['shape'])==dims,'inconsistent six-light geometry')
            row['shape']=list(dims);digest=sha(blob)
            p=friendly(dst,Path(c)/role/'data'/f'{sid}_image_{light}.png')
            with p.open('xb') as out:out.write(blob)
            row['lights'][light]=digest;total+=length;members+=1
            if members%1200==0: print(json.dumps(dict(event='normal_rgb_progress',category=c,files=members,seconds=round(time.monotonic()-t,2))),flush=True)
        require(f.tell()==size and not f.read(1),'archive changed size')
    require(h.hexdigest()==pin['sha256'],'archive differs from pinned transported bytes')
    hist={};dims_hist={}
    for role,wanted in (('train',1000),('val',100)):
        require(len(rows[role])==wanted,'incomplete role')
        for sid,row in rows[role].items():
            require(set(row['lights'])==set(range(6)),'incomplete lights')
            hs=[row['lights'][i] for i in range(6)];key=jd(sorted(hs))
            require(key not in registry,'copied entire six-light specimen across audited normal roles')
            registry.add(key)
            shape=str(row['shape']);dims_hist[shape]=dims_hist.get(shape,0)+1
        hist[role]=len(rows[role])
    meta=dict(category=c,archive_bytes=size,archive_sha256=h.hexdigest(),comparison=pin['comparison'],normal_file_count=members,normal_RGB_bytes=total,counts=hist,shape_histogram=dims_hist,seconds=round(time.monotonic()-t,3),finished_utc=utc())
    return rows,meta
def main():
    a=argparse.ArgumentParser(description=__doc__)
    for arg in ('source','prep','job','repo'): a.add_argument('--'+arg,type=Path,required=True)
    o=a.parse_args()
    source=o.source.resolve(strict=True);repo=o.repo.resolve(strict=True);prep=o.prep.resolve(strict=True)
    job=o.job.resolve();require(not job.exists() and not job.is_relative_to(repo) and not source.is_relative_to(job) and not job.is_relative_to(source),'fresh isolated job required')
    summary=json.loads(prep.read_text(encoding='utf-8'));pins={row['category']:{'bytes':row['size_bytes'],'comparison':row['evidence_type'],'sha256':row['sha256']} for row in summary['archives']}
    require(set(pins)==set(CLASSES) and summary['total_tar_bytes']==27185786880,'unexpected pinned archives')
    # This whole-bundle hash was independently read and published in PR72.
    require(sha(prep.read_bytes())=='c8bdc90c1320dea90f8604265a357233f807f3268d943eda59637be099511e7d','wrong original summary')
    for c in CLASSES:
        p=source/(c+'.tar');require(p.is_file() and p.stat().st_size==pins[c]['bytes'],'missing archive')
    require(shutil.disk_usage(job.parent).free>=32*2**30,'less than 32GiB free for source and normal-state budget')
    import sys
    sys.path.insert(0,str(repo))
    from tools.task022.design import split
    job.mkdir();dataset=job/'normal_rgb_only';dataset.mkdir();registry=set();results=[];t=time.monotonic()
    write(job/'extraction-started.json',dict(utc=utc(),status='PREPARATORY_NORMAL_ONLY',source_license_scope='author public research invitation; cite Bonfiglioli et al. ACCV2022; local research only; no redistribution',source_authenticity='8 pinned mirror snapshots and 2 prior independent copies of official provider objects; no authenticated publisher digest; do not claim 8 mirror files proven equal to author original',public_test_payload_access=0,private_test_payload_access=0))
    try:
        for c in CLASSES:
            rows,meta=extract(source/(c+'.tar'),c,dataset,pins[c],registry)
            pick=split(c,list(rows['train']),list(rows['val']))
            # IDs and image hashes must stay outside git.
            priv={role:{str(i):v for i,v in vals.items()} for role,vals in rows.items()}
            write(job/(c+'.normal-private.json'),dict(rows=priv,selected=pick))
            meta['selection_counts']={k:len(v) for k,v in pick.items()}
            require(meta['selection_counts']=={'reference':18,'calibration':50,'development':50},'split drift')
            require(not set(pick['calibration'])&set(pick['development']),'overlapping val selection')
            results.append(meta)
            write(job/(c+'.extraction-receipt.json'),meta)
            print(json.dumps(dict(event='class_extracted',**meta)),flush=True)
        counts=dict(reference=180,calibration=500,development=500)
        require(len(registry)==11000 and sum(r['normal_file_count'] for r in results)==66000,'global counts mismatch')
        evidence=dict(status='PASS_NORMAL_ONLY_CUSTODY_PREPARATION',confirmation_status='NOT_FORMAL_DATASET_BINDING',utc=utc(),seconds=round(time.monotonic()-t,2),archives=results,normal_role_counts=counts,
            audited_normal_specimens=len(registry),normal_files=66000,total_normal_bytes=sum(r['normal_RGB_bytes'] for r in results),duplicates=0,
            normal_rgb_png_crc_verifications=66000,public_rgb_members_extracted=0,public_mask_or_label_members_extracted=0,private_members_extracted=0,
            raw_whole_archive_hashes_match=10,source_snapshot='pinned prior transport SHA records; no publisher digest asserted',reference_selection_seed=420220)
        write(job/'normal-extraction-summary.json',evidence)
        print(json.dumps({k:v for k,v in evidence.items() if k!='archives'}),flush=True)
    except Exception as e:
        write(job/'extraction-failure.json',dict(status='BLOCKED',exception=type(e).__name__,reason=str(e),sealed_classes=len(results),utc=utc()));raise
if __name__=='__main__':main()
