"""Fresh formal dataset root containing only verified, hardlinked normal RGB.
No test discovery/read, no formal receipt, no CUDA, no new download.
"""
import argparse,hashlib,json,os,stat,time
from pathlib import Path
from datetime import datetime,timezone
def req(ok,msg):
    if not ok:raise ValueError(msg)
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def ddi(obj):return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def utc():return datetime.now(timezone.utc).isoformat()
def write(p,o):
    with p.open('x',encoding='utf-8',newline='\n') as f:json.dump(o,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
def ordinary_dir(p):return p.is_dir() and not p.is_symlink() and not (hasattr(p,'is_junction') and p.is_junction())
def main():
    a=argparse.ArgumentParser()
    for k in ('preliminary','job'):a.add_argument('--'+k,type=Path,required=True)
    o=a.parse_args();pre=o.preliminary.resolve(strict=True);job=o.job.resolve();source=pre/'normal_rgb_only';dataset=job/'dataset'
    req(not job.exists() and job.drive==source.drive and not job.is_relative_to(pre),'fresh same-volume root required')
    ex=read(pre/'normal-extraction-summary.json');rb=read(pre/'native-normal-readback-summary.json');fit=read(pre/'preparatory_fit'/'all-classes-preparatory-summary.json')
    req(ex['status']=='PASS_NORMAL_ONLY_CUSTODY_PREPARATION' and rb['status']=='PASS_ALL_NORMAL_RGB_READBACK' and fit['status']=='PASS_PREPARATORY_NORMAL_ONLY_NOT_FORMAL_FREEZE' and not fit['formal_normal_freeze_created'] and rb['extraction_sha256']==sha(pre/'normal-extraction-summary.json'),'normal prep verification')
    classes=sorted(fit['classes']);req(len(classes)==10 and ordinary_dir(source) and {p.name for p in source.iterdir()}==set(classes),'normal only required')
    job.mkdir();dataset.mkdir();write(job/'normal-root-preparation-started.json',dict(utc=utc(),no_test_material_opened=True,source='already verified preparatory normal RGB',method='same-volume hardlinks to freshly reread exact normal bytes'))
    registry=set();counts={};total_bytes=0;start=time.monotonic()
    try:
        for c in classes:
            mf=pre/(c+'.normal-private.json');m=read(mf)
            req(sha(mf)==rb['classes'][c]['private_manifest_sha256'],'normal manifest changed')
            r=source/c;req(ordinary_dir(r) and {p.name for p in r.iterdir()}=={'train','val'},'normal role root')
            count=0
            for role,want in (('train',1000),('val',100)):
                rd=r/role;sd=rd/'data';dst=dataset/c/role/'data'
                req(ordinary_dir(rd) and {p.name for p in rd.iterdir()}=={'data'} and ordinary_dir(sd),'normal role folder')
                dst.mkdir(parents=True,exist_ok=False);rows=m['rows'][role]
                req(len(rows)==want and {p.name for p in sd.iterdir()}=={z['id']+'_image_'+str(i)+'.png' for z in rows.values() for i in range(6)},'normal cohort membership difference')
                for row in rows.values():
                    hs=[]
                    for i in range(6):
                        name=row['id']+'_image_'+str(i)+'.png'
                        src=sd/name;p=dst/name;before=src.lstat();req(stat.S_ISREG(before.st_mode) and not src.is_symlink(),'expected regular file')
                        h=sha(src);req(h==row['lights'][str(i)],'normal source digest changed')
                        now=src.stat();req((before.st_size,before.st_mtime_ns,before.st_ino)==(now.st_size,now.st_mtime_ns,now.st_ino),'normal source changed in read')
                        os.link(src,p,follow_symlinks=False);req(os.path.samefile(src,p),'not same immutable normal bytes')
                        hs.append(h);count+=1;total_bytes+=now.st_size
                    key=ddi(sorted(hs));req(key not in registry,'normal duplicate identity');registry.add(key)
            req(count==6600,'normal class size');counts[c]=count
            print(json.dumps(dict(category=c,files=count,covered_classes=len(counts),elapsed_seconds=round(time.monotonic()-start,2))),flush=True)
        req(len(registry)==11000 and sum(counts.values())==66000 and total_bytes==ex['total_normal_bytes'],'normal root totals')
        write(job/'normal-root-preparation.json',dict(status='PASS_FRESH_FORMAL_ROOT_NORMAL_ONLY_NOT_FROZEN',utc=utc(),normal_images=66000,normal_specimens=11000,normal_bytes=total_bytes,per_class=counts,private_manifests_digest=rb['private_manifests_digest'],source_extraction_sha=sha(pre/'normal-extraction-summary.json'),native_readback_sha=sha(pre/'native-normal-readback-summary.json'),samefile_hardlinks_verified=66000,public_payload_reads=0,private_payload_reads=0,formal_receipt_created=False,elapsed_seconds=round(time.monotonic()-start,2)))
        print('PASS formal root normal-only preparation')
    except Exception as e:write(job/'normal-root-failure.json',dict(exception=type(e).__name__,reason=str(e),covered_classes=len(counts)));raise
if __name__=='__main__':main()
