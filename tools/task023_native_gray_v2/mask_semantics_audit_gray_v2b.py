"""Independent audit of already-generated mask pack only; never decodes raw source or retries labelprep.
Compares exact historical C-order boolean pixel serialization and per-class frozen counts.
"""
from pathlib import Path
import sys,hashlib,json,stat
import numpy as np
from scipy import ndimage
CL=['Bird','Car','Cube','Dice','Doll','Holder','Motor','Ring','Teapot','Tube']
F='7b721be6f516985ad17125b9bac970b5ef8be6bcee125533749aae7399df50ee'
PROD='37173f5525f5bb9803bf1966cf1b1c9630539337'
def ck(x,m):
 if not x:raise ValueError(m)
def h(p):
 d=hashlib.sha256()
 with Path(p).open('rb')as f:
  for b in iter(lambda:f.read(4<<20),b''):d.update(b)
 return d.hexdigest()
def load(p):return json.loads(Path(p).read_bytes())
def sealed_regular(path):
 p=Path(path)
 try:
  q=p.lstat();return p.is_absolute() and p.resolve(strict=True)==p and stat.S_ISREG(q.st_mode) and not(q.st_mode&0o222)
 except OSError:return False
def one_class(path,shape):
 p=Path(path)
 ck(p.is_absolute() and p.resolve(strict=True)==p and stat.S_ISREG(p.lstat().st_mode),'noncanonical prepared mask')
 a=np.load(p,mmap_mode='r',allow_pickle=False)
 ck(a.shape==shape and a.dtype==np.bool_,'prepared mask geometry or dtype')
 sha=hashlib.sha256();positive=regions=tiny=0
 for specimen in a:
  sha.update(specimen.tobytes(order='C'))
  for view in specimen:
   positive+=int(np.count_nonzero(view))
   labels,n=ndimage.label(view,structure=np.ones((3,3),bool));areas=np.bincount(labels.ravel())[1:]
   regions+=int(n);tiny+=int(np.sum(areas<196))
 return dict(mask_sha256=sha.hexdigest(),npy_file_sha256=h(p),objects=len(a),views=len(a)*a.shape[1],positive=positive,regions=regions,tiny=tiny)
def run(pack,projection,gate,gate_sha,claim,claim_sha,pins,pin_sha,out):
 ck(h(gate)==gate_sha and h(claim)==claim_sha and h(pins)==pin_sha,'independent authority receipt pin')
 g=load(gate);e=load(claim);hist=load(pins)
 ck(g['status']=='PASS_LABEL_ROLE_ADMISSION' and g['owner_review']==6504378725 and g['delegated_review_comment']==8058375155 and g['gray_derivative_sha256']=='699463367330d80420b9afe4f64628acadba3ff7a973126cb07365c529715cfc' and g['root_approved_for_once'] is True and g['independent_review_signed'] is True and e['role']=='labelprep' and e['attempt']==1 and e['admission_sha256']==gate_sha and e['owner_review']==6504378725 and e['delegated_review_comment']==8058375155,'only independent once-only labelprep result eligible')
 p=load(projection);idxpath=Path(p['stage'])/'prediction'/'prediction-index.json';idx=load(idxpath)
 ck(h(projection)==g['projection_sha256']==e['projection_sha256'] and h(idxpath)==p['index_sha256']==g['index_sha256'] and Path(p['stage'])/'labels-pack'==pack and set(idx['classes'])==set(CL),'prepared input not bound to projected index')
 ck(hist['schema']=='task023-frozen-historical-mask-pins-v1' and hist['review_ref']=='7f2f699c7aa3148b0a4c91474643d1e13b885aaf' and set(hist['classes'])==set(CL),'historical pins schema')
 pp=pack/'proof.json';proof_locked=sealed_regular(pp);proof=load(pp) if proof_locked else None
 if proof:
  ck(proof['source_manifest_sha256']==g['source_manifest_sha256'] and proof['prediction_index_sha256']==p['index_sha256'] and proof['freeze_sha256']==F and proof['producer_commit_sha']==PROD and proof['task_key_commitment_sha256']==g['task_key_commitment_sha256'],'labelprep proof not bound')
 old={'positive':88383,'regions':5681,'tiny':5645}; rows={};counts=dict(positive=0,regions=0,tiny=0)
 for c in CL:
  a=pack/(c+'.npy');wanted=hist['classes'][c]
  if not a.exists():
   rows[c]={'status':'NOT_WRITTEN','historical_mask_sha256':wanted['mask_sha256']};continue
  # A preallocated .npy can be incomplete. The original labelprep chmod after filling a class is the durable lock.
  if not sealed_regular(a):
   rows[c]={'status':'UNSEALED_PREALLOCATED_NOT_READ','historical_mask_sha256':wanted['mask_sha256']};continue
  try:
   now=one_class(a,(69 if c=='Holder' else 70,12,224,224))
   equality=now['mask_sha256']==wanted['mask_sha256'];delta={k:now[k]-wanted[k]for k in counts}
   rows[c]={'status':'MATCH' if equality and all(v==0 for v in delta.values())else 'MISMATCH','historical_mask_sha256':wanted['mask_sha256'],'prepared':now,'historical_counts':{k:wanted[k]for k in counts},'count_differences':delta}
   for k in counts:counts[k]+=now[k]
  except (OSError,ValueError) as exc:rows[c]={'status':'INVALID_PREPARED_ARRAY','error_type':type(exc).__name__,'historical_mask_sha256':wanted['mask_sha256']}
 lp=pack/'labels.json';label_locked=sealed_regular(lp);label_sha=h(lp)if label_locked else None;order=False
 if label_sha is not None:
  label=load(lp)
  order=label.get('prediction_index_sha256')==p['index_sha256'] and label.get('role')=='seen-eval-scoring-only' and set(label['classes'])==set(CL) and all(label['classes'][c]['ids']==idx['classes'][c]['ids'] and set(label['classes'][c]['labels'])=={0,1} and len(label['classes'][c]['labels'])==hist['classes'][c]['objects'] and label['classes'][c]['labels'].count(0)==20 and label['classes'][c]['masks']['sha256']==rows[c].get('prepared',{}).get('npy_file_sha256') for c in CL)
 equal=all(v['status']=='MATCH'for v in rows.values())
 passok=bool(equal and counts==old and proof and proof['status']=='PASS' and proof['label_manifest_sha256']==label_sha and order)
 rec=dict(schema='task023-mask-semantics-independent-audit-v1',status='PASS_FROZEN_MASK_SEMANTICS' if passok else 'BLOCKED_MASK_SEMANTICS_MISMATCH',review=6504378725,prediction_index_sha256=p['index_sha256'],projection_sha256=h(projection),label_role_admission_sha256=gate_sha,original_labelprep_event_claim_sha256=claim_sha,independent_historical_pins_sha256=pin_sha,label_manifest_sha256=label_sha,label_proof_sha256=h(pp)if proof else None,prepared_proof_status=proof['status']if proof else 'NOT_WRITTEN',mask_sha256_all_ten_match=equal,opaque_label_order_verified=bool(order),opaque_label_order_status='VERIFIED' if order else ('NOT_AVAILABLE_UNSEALED_LABEL_MANIFEST' if lp.exists() else 'NOT_AVAILABLE_NO_SEALED_LABEL_MANIFEST') if label_sha is None else 'MISMATCH',label_manifest_lock_proven=label_locked,label_proof_lock_proven=proof_locked,gray_derivative_sha256=g['gray_derivative_sha256'],delegated_review_comment=8058375155,expected_historical_counts=old,prepared_completed_locked_class_counts=counts,classes=rows,completed_locked_classes=sum(v['status']in ('MATCH','MISMATCH')for v in rows.values()),original_pixel_serialization='numpy bool C-order raw pixel bytes, specimen then view',new_labelprep_attempts=0,new_score_attempts=0,raw_source_or_task_key_opened=False,eligible_for_separate_score_admission=passok,score_authorized=False)
 with Path(out).open('x',encoding='utf-8',newline='\n')as f:json.dump(rec,f,sort_keys=True,indent=2,allow_nan=False);f.write('\n')
 print(rec['status'],h(out))
if __name__=='__main__':
 a=sys.argv[1:];ck(len(a)==9,'pack projection gate gateSHA claim claimSHA pins pinsSHA output');run(Path(a[0]),Path(a[1]),Path(a[2]),a[3],Path(a[4]),a[5],Path(a[6]),a[7],Path(a[8]))
