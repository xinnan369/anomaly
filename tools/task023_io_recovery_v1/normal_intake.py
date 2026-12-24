"""Independent read-only revalidation of exact pinned 495 normal references; no image or scoring input."""
from pathlib import Path
import sys,hashlib,json,os,stat,time
import recovery_worker as W
def reg(p):
 a=p.lstat();assert stat.S_ISREG(a.st_mode) and not p.is_symlink() and not (getattr(a,'st_file_attributes',0)&1024);return p
def check(root,out):
 f=reg(root/'freeze.json');assert W.hs(f)==W.FREEZE;fr=W.load(f);assert fr['producer_commit_sha']==W.PROD
 rc={'probe':'probe','fit':'fit','cal':'calibration','dev':'development'}
 assert set(fr['receipts'])==set(rc);refs={}
 for k,d in rc.items():
  rel=d+'/receipt.json';j=fr['receipts'][k];assert j['path']==rel and W.hs(reg(root/d/'receipt.json'))==j['sha256'];refs[rel]=j['sha256']
 f0=W.load(root/'fit'/'receipt.json');assert set(f0['classes'])==set(W.CLASSES)
 start=W.now();total=0;count=0
 for c in W.CLASSES:
  x=reg(root/'fit'/c/'fit.json');h=W.hs(x);assert h==f0['classes'][c]['sha256'];refs[f'fit/{c}/fit.json']=h
  z=W.load(x);assert z['role']=='fit' and len(z['ids'])==18 and set(map(int,z['views']))==set(range(12))
  for j in range(12):
   banks=z['views'][str(j)]['bank'];assert set(banks)==set('OHVD')
   for ph in ('O','H','V','D'):
    b=banks[ph];rel=f'{c}/{j:02d}-{ph}.npy';assert b['path']==rel and (b['role'],b['category'],b['view'],b['phase'],b['producer_commit_sha'])==('fit',c,j,ph,W.PROD)
    p=reg(root/'fit'/rel);assert W.hs(p)==b['sha256'];refs['fit/'+rel]=b['sha256'];count+=1;total+=p.stat().st_size
  print('NORMAL_CLASS_HASHED',c,count,flush=True)
 refs['freeze.json']=W.FREEZE;assert len(refs)==495 and count==480
 digest=hashlib.sha256(json.dumps(refs,sort_keys=True,separators=(',',':')).encode()).hexdigest()
 W.put(out,dict(schema='task023-io-recovery-normal-intake-v1',status='PASS_NORMAL_495',start=start,end=W.now(),normal_freeze_sha256=W.FREEZE,producer_commit_sha=W.PROD,freeze_and_receipts=5,class_fit_records=10,normal_banks=count,normal_bank_bytes=total,total_files=495,typed_content_digest_sha256=digest,labels_masks_opened=False,prediction_started=False))
if __name__=='__main__':check(Path(sys.argv[1]),Path(sys.argv[2]))
