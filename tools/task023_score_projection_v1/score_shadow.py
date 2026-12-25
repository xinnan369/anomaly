"""Prepare a private, scoring-only, dual-origin projection. Never mutate a sealed prediction.
The physical shadow must later be mounted at the original, freeze-bound logical root by a separate role.
Only audited class metadata is read at preparation; the frozen scorer independently rereads all arrays.
"""
from pathlib import Path
import json,hashlib,os,stat,sys,re
CL=['Bird','Car','Cube','Dice','Doll','Holder','Motor','Ring','Teapot','Tube']
M={'A','B','B40','C20','P','R20'}
A='113edcb6381ce04bd549122426198290dc81bcb57f3d719acf266938e9e5cb6c'
EVENT='03927eff6d064b48a5f344a72d2b1d6ca74f853a9ddda3c45b59751c4a99dc14'
SUFFIX='9e6a124cbc7a134c8990486f6a683d91896de322d2b313862fca90f8f76b2310'
ATT='9f1232ac9261369403a3793b1d793a7ac8a431e8343371191e697c829d9fc7cf'
FAIL='1121f5a20498e0774d6d8576ebad3686ed32fe56f7b28cf4c3bdd9c7f3fdfeea'
F='7b721be6f516985ad17125b9bac970b5ef8be6bcee125533749aae7399df50ee'
CAT='8ec39b50a4af341ff1c3f0f216b9738c6d017e5b936ddc2d9f7e07b6b629a1b8'
PROD='37173f5525f5bb9803bf1966cf1b1c9630539337'
RUNTIME='47ab7747c368a43245624c0d8a9f00cda2dc0d1a7727d9889f257afb309477c4'
OWNER=8028946023
AUTH_COMMIT='b45268c9b885991ec889cc78ac56191675ec35b5'
def ck(x,m):
 if not x:raise ValueError(m)
def h(p):
 v=hashlib.sha256()
 with Path(p).open('rb')as f:
  for b in iter(lambda:f.read(4<<20),b''):v.update(b)
 return v.hexdigest()
def he(s):return isinstance(s,str) and re.fullmatch('[0-9a-f]{64}',s) is not None
def load(p):
 def obj(pairs):
  ck(len(pairs)==len(dict(pairs)),'duplicate JSON field');return dict(pairs)
 return json.loads(Path(p).read_bytes(),object_pairs_hook=obj)
def reg(p):
 p=Path(p);s=p.lstat();ck(p.is_absolute() and p.resolve(strict=True)==p and stat.S_ISREG(s.st_mode) and not (getattr(s,'st_file_attributes',0)&1024),'unbound regular file');return p
def di(p):
 p=Path(p);s=p.lstat();ck(p.is_absolute() and p.resolve(strict=True)==p and stat.S_ISDIR(s.st_mode) and not(getattr(s,'st_file_attributes',0)&1024),'unbound directory');return p
def put(p,obj):
 with p.open('x',encoding='utf-8',newline='\n')as f:json.dump(obj,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n')
def bytes_copy(src,dst,digest):
 data=reg(src).read_bytes();ck(hashlib.sha256(data).hexdigest()==digest,'normal receipt digest mismatch')
 dst.parent.mkdir(exist_ok=True,parents=True)
 with dst.open('xb')as f:f.write(data)
 ck(h(dst)==digest,'copy readback')
def assemble(history,recovery,audit,*,synthetic=False):
 # synthetic=True is called only in the mock fixture tests, never by any real entry.
 ck(set(audit['class_seals'])==set(CL),'missing audit classes')
 ix=dict(schema='task023-predictions-v1',source_catalog_sha256=CAT,producer_commit_sha=PROD,freeze_sha256=F,classes={},class_seals={},diagnostic_seals={},runtime_class_seals={},runtime_amendment_sha256=RUNTIME,io_recovery_provenance=dict(schema='task023-dual-origin-score-projection-v1',original_attempt_sha256=ATT,original_failure_sha256=FAIL,recovery_event_sha256=EVENT,suffix_index_sha256=SUFFIX,independent_audit_sha256=A,accepted_evidence_commit=AUTH_COMMIT,old_class_recomputations=0,original_attempts=1,recovery_events=1,score_projection_only=True,origins={}))
 ids=set();mounts={}
 for i,c in enumerate(CL):
  origin='historical_read_only' if i<5 else 'recovery_event_1'
  a=audit['class_seals'][c];ck(a['origin']==origin and a['relative_class_dir']==c and a['methods']==6,'audit provenance mismatch')
  q=di((history if i<5 else recovery)/c);expected={s+'.npy'for s in M}|{'class-seal.json','runtime-seal.json','diagnostics.json'}
  ck({x.name for x in q.iterdir()}==expected,'projected class contains unexpected files')
  for n in expected:reg(q/n)
  seal,rt,doc=q/'class-seal.json',q/'runtime-seal.json',q/'diagnostics.json';r=load(seal)
  ck(h(seal)==a['class_seal_sha256'] and h(rt)==a['runtime_seal_sha256'] and h(doc)==a['diagnostics_sha256'] and load(rt)=={'amendment_sha256':RUNTIME,'class_seal_sha256':a['class_seal_sha256']},'seal lineage differs')
  ck(set(r)=={'producer_commit_sha','freeze_sha256','source_catalog_sha256','diagnostics_sha256','ids','methods'} and r['producer_commit_sha']==PROD and r['freeze_sha256']==F and r['source_catalog_sha256']==CAT and r['diagnostics_sha256']==a['diagnostics_sha256'],'wrong frozen producer or catalog')
  oid=r['ids'];need=2 if synthetic else 69 if c=='Holder' else 70
  ck(len(oid)==len(set(oid))==need and all(he(k) for k in oid) and not ids.intersection(oid),'opaque order or overlap')
  ids.update(oid);ck(set(r['methods'])==M,'method list')
  for m in M:ck(set(r['methods'][m])=={'path','sha256'} and r['methods'][m]['path']==c+'/'+m+'.npy' and he(r['methods'][m]['sha256']),'invalid scientific path record')
  ix['classes'][c]={'ids':oid,'methods':r['methods']}
  for k,n,key in [('class_seals','class-seal.json','class_seal_sha256'),('diagnostic_seals','diagnostics.json','diagnostics_sha256'),('runtime_class_seals','runtime-seal.json','runtime_seal_sha256')]:
   ix[k][c]={'path':c+'/'+n,'sha256':a[key]}
  ix['io_recovery_provenance']['origins'][c]=origin;mounts[c]=str(q)
 ck(len(ids)==(20 if synthetic else 699),'wrong identity count')
 return ix,mounts
def prepare(old,rec,receipt,control,stage):
 ck(h(reg(receipt))==A,'independent ten-class audit hash changed');a=load(receipt)
 ck(a['status']=='PASS_TEN_CLASS_PREDICTION_CUSTODY_ONLY' and a['objects']==699 and a['verified_rgb_views']==8388 and a['verified_prediction_arrays']==60 and a['verified_array_bytes']==10101038592 and a['original_attempts']==a['separate_recovery_events']==1 and a['redone_first_five']==0 and a['labels_masks_or_scores'] is False,'independent audit did not pass')
 ck(a['recovery_event_sha256']==EVENT and a['suffix_index_sha256']==SUFFIX and a['original_attempt_sha256']==ATT and a['original_failure_sha256']==FAIL and a['source_catalog_sha256']==CAT and a['normal_freeze_sha256']==F and a['producer_commit_sha']==PROD,'audit binding')
 old,rec=di(old),di(rec)
 history=di(old/'prediction');ck(h(reg(history/'attempt.json'))==ATT and h(reg(history/'failure.json'))==FAIL and not (history/'prediction-index.json').exists(),'old attempt modified')
 ck(h(reg(rec/'recovery-event.json'))==EVENT and h(reg(rec/'suffix-index.json'))==SUFFIX and not (rec/'recovery-failure.json').exists(),'suffix event changed')
 ck(reg(old/'freeze.json') and h(old/'freeze.json')==F,'frozen normal file changed');freeze=load(old/'freeze.json')
 ck(freeze['producer_commit_sha']==PROD and freeze['normal_gates']==freeze['resource_probe']=='PASS' and freeze['score_attempt_dir']=='score' and freeze['score_budget_seconds']==86400,'original score authorization differs')
 for p in (control,stage):ck(not p.exists() and p.is_absolute() and p.parent.resolve(strict=True)==p.parent and not p.is_relative_to(old) and not p.is_relative_to(rec),'non-isolated shadow')
 ix,mounts=assemble(history,rec,a)
 stage.mkdir(exist_ok=False)
 bytes_copy(old/'freeze.json',stage/'freeze.json',F)
 receipts={'probe/receipt.json','fit/receipt.json','calibration/receipt.json','development/receipt.json'}
 for item in freeze['receipts'].values():
  rel=item['path'];ck(rel in receipts,'wrong freeze receipt');bytes_copy(old/rel,stage/rel,item['sha256']);receipts.remove(rel)
 ck(not receipts,'missing normal receipt')
 pred=stage/'prediction';pred.mkdir()
 for c in CL:(pred/c).mkdir()
 put(pred/'prediction-index.json',ix)
 # The physical shadow paths are private; only the anonymous receipt may be published.
 control.mkdir(exist_ok=False)
 put(control/'private-projection.json',dict(schema='task023-score-private-projection-v1',stage=str(stage),logical_state=str(old),old=str(history),recovered=str(rec),classes=mounts,freeze_sha256=F,index_sha256=h(pred/'prediction-index.json'),audit_sha256=A,runtime_sha256=RUNTIME,old_attempt_sha256=ATT,old_failure_sha256=FAIL,source_catalog_sha256=CAT,producer_sha=PROD,normal_files=['freeze.json','probe/receipt.json','fit/receipt.json','calibration/receipt.json','development/receipt.json']))
 put(control/'projection-receipt.json',dict(schema='task023-score-projection-receipt-v1',status='BUILT_METADATA_ONLY_NOT_LABELS_AUTHORIZED',published_prediction_audit_commit=AUTH_COMMIT,prediction_audit_sha256=A,projection_sha256=h(control/'private-projection.json'),index_sha256=h(pred/'prediction-index.json'),source_catalog_sha256=CAT,normal_freeze_sha256=F,prediction_origins=ix['io_recovery_provenance']['origins'],old_class_recomputations=0,frozen_caps_seconds=86400,scientific_output_modified=False,labels_masks_scores_opened=False))
 print('PRIVATE_SCORE_PROJECTION_METADATA_READY',h(control/'projection-receipt.json'))
if __name__=='__main__':
 ck(len(sys.argv)==6,'old/recovery/audit/control/shadow paths required');prepare(*(Path(x)for x in sys.argv[1:]))
