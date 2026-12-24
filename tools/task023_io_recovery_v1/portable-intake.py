from pathlib import Path
import hashlib,json,os,sys,time,stat,shutil,re,datetime,traceback
import numpy as np
# Usage (Windows; fresh, existing output/intake folder): OUTPUT NORMAL_STATE RGB_ROLE CUSTODY_PROOFS ORIGINAL_RUN NORMAL_JOB
if len(sys.argv)!=7:raise SystemExit('six path arguments required')
BASE,OLD,ROLE,CUST,RUN,NORMAL_JOB=(Path(x).resolve(strict=True) for x in sys.argv[1:]);P=OLD/'prediction'
CAT='8ec39b50a4af341ff1c3f0f216b9738c6d017e5b936ddc2d9f7e07b6b629a1b8'
PROOF='8a9c8ee2cc885126fafcfbb0d8113bd96b60700781aa9558b56fb96451c9b7c0'
FREEZE='7b721be6f516985ad17125b9bac970b5ef8be6bcee125533749aae7399df50ee'
ATT='9f1232ac9261369403a3793b1d793a7ac8a431e8343371191e697c829d9fc7cf'
FAIL='1121f5a20498e0774d6d8576ebad3686ed32fe56f7b28cf4c3bdd9c7f3fdfeea'
AUD='82ff0cd7ea9994895efa4f3b45c4f5ceeaed6dcc81920bb568ed38257b938302'
RUNTIME='47ab7747c368a43245624c0d8a9f00cda2dc0d1a7727d9889f257afb309477c4'
JOB='9ab919f8751c983116d2406b8837b7847c1176489c8129dd391d78ac7ebd182f'
PROD='37173f5525f5bb9803bf1966cf1b1c9630539337'
FIRST=['Bird','Car','Cube','Dice','Doll']; M=['A','B','B40','C20','P','R20']
def ck(x,m):
 if not x:raise ValueError(m)
def sha(p):
 v=hashlib.sha256()
 with p.open('rb') as f:
  while True:
   b=f.read(4<<20)
   if not b:break
   v.update(b)
 return v.hexdigest()
def jsonload(p):return json.loads(p.read_bytes())
def regular(p):
 s=p.lstat();return stat.S_ISREG(s.st_mode) and not(s.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT)
def nodirlink(p):return p.is_dir() and not(p.lstat().st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT)
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def emit(stage,**kw):
 with (BASE/'intake'/'events.jsonl').open('a',encoding='ascii') as f:
  f.write(json.dumps(dict(stage=stage,utc=now(),**kw),sort_keys=True)+'\n');f.flush();os.fsync(f.fileno())
def put(p,x):
 b=(json.dumps(x,sort_keys=True,separators=(',',':'))+'\n').encode()
 with p.open('xb') as f:f.write(b);f.flush();os.fsync(f.fileno())
 ck(sha(p)==hashlib.sha256(b).hexdigest(),'receipt readback')
def meta():
 ck(sha(CUST/'handoff.json')==AUD and sha(CUST/'seen-rgb.json')==PROOF and sha(ROLE/'catalog.json')==CAT,'frozen RGB catalog/proof mismatch')
 h=jsonload(CUST/'handoff.json');ck(h['slots']==h['distinct_verified_rgb_blobs']==83880 and h['historical_seals']==120 and h['normal_overlap']==0 and h['normal_freeze_sha256']==FREEZE and h['sha256']==CAT,'accepted custody counts/bindings')
 ck(sha(OLD/'freeze.json')==FREEZE and sha(NORMAL_JOB)==JOB and sha(P/'attempt.json')==ATT and sha(P/'failure.json')==FAIL and sha(RUN/'PREDICTION.stderr.log')=='cf5bbe097d22961469c4d58ba22a060b02867fed2440662036017d63c2084675' and not (P/'prediction-index.json').exists(),'historical run/failure mismatch')
 ck(jsonload(P/'failure.json')['status']=='INTERRUPTED_NO_CLASS_RETRY','failure not pinned to interrupted attempt')
 ck(nodirlink(ROLE) and nodirlink(ROLE/'blobs') and regular(ROLE/'catalog.json') and {x.name for x in ROLE.iterdir()}=={'blobs','catalog.json'},'RGB-only role root not canonical')
 c=jsonload(ROLE/'catalog.json')['classes']; d={};ids=set()
 for name,r in c.items():
  ck(len(r['ids'])==len(r['frames']),'count')
  for oid,views in zip(r['ids'],r['frames']):
   ck(re.fullmatch('[0-9a-f]{64}',oid) and oid not in ids and len(views)==12,'anonymous order');ids.add(oid)
   for vi,rows in enumerate(views):
    ck(len(rows)==10,'lamps')
    for li,x in enumerate(rows,1):
     k=x['sha256'];ck(set(x)=={'view_index','lamp','sha256','bytes','category','opaque_id'} and x['category']==name and x['opaque_id']==oid and x['view_index']==vi and x['lamp']==li and re.fullmatch('[0-9a-f]{64}',k) and k not in d,'bound slot')
     d[k]=x['bytes']
 ck(len(c)==10 and len(ids)==699 and len(d)==83880 and sum(d.values())==115286606569,'bound sizes')
 return c,d
def main():
 ck(not (BASE/'intake'/'events.jsonl').exists(),'prior intake')
 start=now();emit('POST_RECONNECT_INTAKE_START',pid=os.getpid())
 c,blobs=meta();ck(shutil.disk_usage(ROLE).free>=101*(1<<30) and shutil.disk_usage(BASE).free>=35*(1<<30),'disk reserve')
 ck({x.name for x in P.iterdir() if x.is_dir()}==set(FIRST+['Holder']) and not (P/'Holder'/'class-seal.json').exists() and not (P/'Holder'/'runtime-seal.json').exists(),'interrupted class layout')
 ck({x.name for x in (P/'Holder').iterdir()}=={m+'.npy' for m in M},'partial set')
 ck({x.name for x in (ROLE/'blobs').iterdir()}=={k+'.png' for k in blobs},'unexpected role listing')
 sealed={};oldout=0;partial={};emit('METADATA_ACCEPTED',items=699,slots=len(blobs),overlap=0,attempts_created=0)
 for name in FIRST:
  q=P/name;index=jsonload(q/'class-seal.json');rt=jsonload(q/'runtime-seal.json');hs=sha(q/'class-seal.json')
  ck(set(index)=={'ids','methods','diagnostics_sha256','producer_commit_sha','freeze_sha256','source_catalog_sha256'} and index['ids']==c[name]['ids'] and index['producer_commit_sha']==PROD and index['freeze_sha256']==FREEZE and index['source_catalog_sha256']==CAT and set(index['methods'])==set(M) and sha(q/'diagnostics.json')==index['diagnostics_sha256'],'sealed class metadata')
  ck(rt=={'amendment_sha256':RUNTIME,'class_seal_sha256':hs},'runtime seal')
  ck({v.name for v in q.iterdir()}=={m+'.npy' for m in M}|{'diagnostics.json','class-seal.json','runtime-seal.json'},'sealed file set')
  for m in M:
   f=q/(m+'.npy');ck(regular(f) and index['methods'][m]==dict(path=name+'/'+m+'.npy',sha256=sha(f)),'sealed prediction checksum')
   arr=np.load(f,mmap_mode='r',allow_pickle=False);ck(arr.shape==(len(c[name]['ids']),12,224,224) and arr.dtype==np.float32 and all(np.isfinite(row).all() for row in arr),'sealed prediction shape/finite');del arr;oldout+=f.stat().st_size
  sealed[name]={'class_seal_sha256':hs,'runtime_seal_sha256':sha(q/'runtime-seal.json'),'methods':len(M)}
  emit('HISTORICAL_CLASS_REREAD',name=name,completed=len(sealed))
 for m in M:
  p=P/'Holder'/(m+'.npy');ck(regular(p),'interrupted output type');partial[m]={'bytes':p.stat().st_size,'sha256':sha(p)}
 put(BASE/'intake'/'preserved-evidence.json',dict(attempt_sha256=ATT,failure_sha256=FAIL,complete=sealed,partial_holder=partial,complete_array_bytes=oldout,partial_is_evidence_only=True))
 # Read in existing filesystem enumeration order to limit HDD seeks; map each immutable opaque name to its pinned content hash.
 read=0;n=0;t0=time.monotonic();emit('RGB_REHASH_STARTED',bytes_expected=sum(blobs.values()))
 with os.scandir(ROLE/'blobs') as it:
  for x in it:
   name=x.name;ck(name.endswith('.png') and name[:-4] in blobs,'name changed');k=name[:-4];r=Path(x.path);ss=r.lstat();expected=blobs.pop(k)
   ck(not ss.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT and stat.S_ISREG(ss.st_mode) and ss.st_size==expected and sha(r)==k,'RGB byte hash mismatch')
   read+=expected;n+=1
   if n%500==0 or n==83880:emit('RGB_REHASH_PROGRESS',files=n,bytes=read,elapsed_s=round(time.monotonic()-t0,2))
 ck(not blobs and n==83880 and read==115286606569,'incomplete rehash');ck(sha(ROLE/'catalog.json')==CAT and sha(CUST/'seen-rgb.json')==PROOF and sha(P/'failure.json')==FAIL and sha(P/'attempt.json')==ATT,'binding changed during rehash')
 rec=dict(schema='task023-io-recovery-intake-v1',status='PASS_POST_RECONNECT_INTAKE',start=start,end=now(),owner_authorization_comment=8028946023,old_handoff_sha256=AUD,catalog_sha256=CAT,proof_sha256=PROOF,normal_freeze_sha256=FREEZE,attempt_sha256=ATT,failure_sha256=FAIL,runtime_amendment_sha256=RUNTIME,items=699,views=8388,slots=n,bytes_independently_reread=read,complete_history_classes=FIRST,complete_history_seals=sealed,old_output_arrays_reread=30,old_output_array_bytes=oldout,partial_holder_preserved=6,preserved_evidence_sha256=sha(BASE/'intake'/'preserved-evidence.json'),scientific_recovery_started=False,labels_masks_opened=False,sha_mismatches=0)
 put(BASE/'intake'/'receipt.json',rec);emit('INTAKE_PASS',receipt_sha256=sha(BASE/'intake'/'receipt.json'))
if __name__=='__main__':
 try:main()
 except BaseException as e:
  emit('STOP_RETAIN_EVIDENCE',error_type=type(e).__name__,reason=str(e)[:150] if isinstance(e,ValueError) else 'I/O or runtime error, see private stderr');raise