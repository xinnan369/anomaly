"""Read back every extracted normal RGB against custody digests, without touching any archive/test files."""
import argparse, hashlib, json, pathlib, time
from datetime import datetime, timezone
def require(ok,msg):
    if not ok:raise ValueError(msg)
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as r:
        for b in iter(lambda:r.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def jd(z): return hashlib.sha256(json.dumps(z,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def write(path,obj):
    with path.open('x',encoding='utf-8',newline='\n') as f:json.dump(obj,f,indent=2,sort_keys=True);f.write('\n')
def main():
    a=argparse.ArgumentParser();a.add_argument('--job',type=pathlib.Path,required=True);o=a.parse_args();j=o.job.resolve(strict=True);root=j/'normal_rgb_only'
    src=j/'normal-extraction-summary.json';s=json.loads(src.read_text(encoding='utf-8'))
    require(s['status']=='PASS_NORMAL_ONLY_CUSTODY_PREPARATION' and len(s['archives'])==10,'wrong custody')
    R={};global_ids=set();count=0;bytes_=0;start=time.monotonic()
    for ar in s['archives']:
        c=ar['category'];p=j/(c+'.normal-private.json');m=json.loads(p.read_text(encoding='utf-8'));n=0;z=0
        for role,wanted in (('train',1000),('val',100)):
            rows=m['rows'][role];d=root/c/role/'data'
            require(d.resolve().is_relative_to(root.resolve()) and not d.is_symlink() and len(rows)==wanted,'role bounds')
            expected={row['id']+'_image_'+str(i)+'.png' for row in rows.values() for i in range(6)}
            require({x.name for x in d.iterdir()}==expected,'unexpected nonnormal or absent member')
            for row in rows.values():
                hs=[]
                for i in range(6):
                    f=d/(row['id']+'_image_'+str(i)+'.png')
                    require(not f.is_symlink() and f.is_file() and f.resolve().is_relative_to(root.resolve()),'linked member')
                    h=sha(f);require(h==row['lights'][str(i)],'normal RGB readback differs')
                    hs.append(h);n+=1;z+=f.stat().st_size
                key=jd(sorted(hs));require(key not in global_ids,'duplicate image set');global_ids.add(key)
        require(n==6600,'class missing')
        R[c]={'files':n,'bytes':z,'private_manifest_sha256':sha(p)}
        count+=n;bytes_+=z
        print(json.dumps(dict(category=c,files=n,total_files=count,elapsed_s=round(time.monotonic()-start,2))),flush=True)
    require(count==66000 and len(global_ids)==11000 and bytes_==s['total_normal_bytes'],'global readback mismatch')
    write(j/'native-normal-readback-summary.json',dict(status='PASS_ALL_NORMAL_RGB_READBACK',extraction_sha256=sha(src),private_manifests_digest=jd({c:z['private_manifest_sha256'] for c,z in R.items()}),classes=R,normal_files=count,normal_specimens=len(global_ids),bytes=bytes_,all_hashes_match=True,test_members_opened=0,utc=datetime.now(timezone.utc).isoformat(),seconds=round(time.monotonic()-start,2)))
    print('PASS 66000 exact normal RGB readback',flush=True)
if __name__=='__main__':main()
