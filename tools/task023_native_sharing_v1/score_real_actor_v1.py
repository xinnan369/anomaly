"""Restricted verification / independent label preparation / frozen CPU score actor.
Only trusted runtime selects role and supplies independently admitted files. No predictor import.
"""
from pathlib import Path
import os,sys,json,hashlib,stat
from types import SimpleNamespace
import numpy as np
from tools.task023 import common,score
import labelprep_shared_native_v1 as lp
from native_shared_contract import NativeSharing
def ck(x,m):
 if not x:raise ValueError(m)
def h(p):
 v=hashlib.sha256()
 with Path(p).open('rb')as f:
  for b in iter(lambda:f.read(4<<20),b''):v.update(b)
 return v.hexdigest()
def ro(p):return bool(os.statvfs(p).f_flag&os.ST_RDONLY)
def main():
 q=json.loads(Path('/contract.json').read_bytes());ck(q['scope']=='OWNER_REVIEW_SCORE_ROLE_V1' and os.getpid()==1 and os.readlink('/proc/self')=='1','private role')
 s=Path(q['logical_state']);index=s/'prediction'/'prediction-index.json';freeze=s/'freeze.json';mode=q['role']
 st={k.strip():v.strip()for k,v in (x.split(':',1) for x in Path('/proc/self/status').read_text().splitlines() if ':'in x)}
 ck(st['NoNewPrivs']=='1' and all(int(st[k],16)==0 for k in ('CapEff','CapPrm','CapInh','CapAmb','CapBnd')) and not Path('/dev/dxg').exists() and os.environ.get('CUDA_VISIBLE_DEVICES')=='','restricted CPU role')
 ck(ro('/') and ro(index) and ro(freeze) and all(ro(s/p/'receipt.json') for p in ('probe','fit','calibration','development')),'frozen files must be readonly')
 ck(h(Path(lp.__file__))=='70215cb0e795885cebf0f0852cb682e6bcba7a7fae523ec900b0b171184c2aa1' and h(Path(score.__file__))=='1003c9a9ed5f5166dacf846fa1462c6a06589c2ecf6bf1aa835406c2a2ce92f6','code identity')
 f=common.verify_normal_freeze(freeze,q['freeze_sha256']);ck(f['score_budget_seconds']==86400 and h(index)==q['index_sha256'],'frozen index/budget changed')
 indexdoc=common.load(index);provenance=indexdoc['io_recovery_provenance']
 ck(provenance['schema']=='task023-dual-origin-score-projection-v1' and provenance['independent_audit_sha256']==q['audit_sha256'] and provenance['original_attempts']==provenance['recovery_events']==1 and not provenance['old_class_recomputations'],'dual-origin binding')
 for c in score.CLASSES:
  part=s/'prediction'/c
  ck(ro(part) and all(ro(part/(m+'.npy')) for m in score.METHODS),'prediction files readonly')
  ck(h(part/'runtime-seal.json')==indexdoc['runtime_class_seals'][c]['sha256'] and common.load(part/'runtime-seal.json')=={'amendment_sha256':indexdoc['runtime_amendment_sha256'],'class_seal_sha256':indexdoc['class_seals'][c]['sha256']},'runtime/class seal binding')
 labels=s/'labels-pack'
 external=['/label-authority','/label-key','/label-source-manifest.json','/label-sharing-manifest.json']
 if mode=='verify':
  ck(not labels.exists() and not(s/'score').exists() and all(not Path(p).exists() for p in external),'verification can see labels/key/score')
  doc,maps,diagnostics=score.prediction_inputs(index,q['index_sha256'],q['freeze_sha256'],f)
  objects=sum(len(x['ids'])for x in doc['classes'].values());n=sum(len(x)for x in maps.values());b=sum(p.stat().st_size for x in maps.values() for p in x.values())
  ck(objects==699 and n==60 and b==10101038592 and set(maps)==set(score.CLASSES) and len(diagnostics)==10,'complete frozen prediction verification')
  print(json.dumps(dict(status='PASS_REAL_DUAL_ORIGIN_FROZEN_PREDICTION_VERIFIER',objects=objects,views=objects*12,classes=len(maps),arrays=n,array_bytes=b,index_sha256=q['index_sha256'],freeze_sha256=q['freeze_sha256'],audit_sha256=q['audit_sha256'],score_sha256=h(Path(score.__file__)),derived_labelprep_sha256=h(Path(lp.__file__)),source_key_or_label_visible=False,labels_opened=False,scientific_attempts_created=0,score_attempts_created=0,all_ten_runtime_seals_verified=True,all_diagnostics_verified=True,all_arrays_readonly=True,all_frozen_receipts_readonly=True),sort_keys=True),flush=True)
 elif mode=='labelprep':
  ck(not labels.exists() and not(s/'score').exists() and all(ro(Path(p))for p in external),'label source must be readonly')
  proof=lp.prepare(freeze,q['freeze_sha256'],index,q['index_sha256'],Path('/label-authority'),Path('/label-source-manifest.json'),q['source_manifest_sha256'],Path('/label-key'),labels,Path('/label-sharing-manifest.json'),q['sharing_manifest_sha256'])
  ck(proof['status']=='PASS','preparation gate did not pass')
  print(json.dumps(dict(status='PASS_LABELPREP_PENDING_INDEPENDENT_PIXEL_SEMANTICS',label_manifest_sha256=proof['label_manifest_sha256'],label_proof_sha256=h(labels/'proof.json'),index_sha256=q['index_sha256'],sharing_sha256=q['sharing_manifest_sha256'],derived_sha256=h(Path(lp.__file__)),scoring_started=False),sort_keys=True),flush=True)
 elif mode=='score':
  ck(not(s/'score').exists() and all(not Path(p).exists() for p in external) and ro(labels),'score role cannot see label source or key')
  score.run(SimpleNamespace(index=str(index),index_sha256=q['index_sha256'],freeze=str(freeze),freeze_sha256=q['freeze_sha256'],labels=str(labels/'labels.json'),labels_sha256=q['label_manifest_sha256'],out=str(s/'score'),official_aupro=False))
 else:raise ValueError('unknown role')
if __name__=='__main__':main()
