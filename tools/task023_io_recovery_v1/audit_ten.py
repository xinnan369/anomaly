"""Independent read-only ten-class custody audit, not the predictor or an evaluator.
Writes a two-origin manifest; never copies or coalesces old outputs, and never requests labels or scores.
"""
from pathlib import Path
import sys,os,stat,re,json
import numpy as np
import recovery_worker as W
def reg(p,where):
 st=p.lstat();W.ck(stat.S_ISREG(st.st_mode) and not (getattr(st,'st_file_attributes',0)&1024) and p.resolve(strict=True)==p and p.is_relative_to(where),'wrong regular file/ownership');return p
def h(p,w):return W.hs(reg(p,w))
def inspect(old,out,catalog,integ,normal,receipt):
 old=old.resolve(strict=True);out=out.resolve(strict=True)
 W.ck(old!=out and not out.is_relative_to(old) and not old.is_relative_to(out) and not (old/'prediction-index.json').exists() and not (out/'prediction-index.json').exists(),'old vs recovered role separation')
 W.ck(W.hs(catalog)==W.CAT and W.hs(integ/'evidence.json')==W.EVID,'catalog/old evidence changed')
 e=W.load(integ/'evidence.json');ir=W.load(integ/'receipt.json');W.validate_documents(W.load(integ/'authorization.json'),ir,e)
 nrm=W.load(normal);W.ck(nrm['status']=='PASS_NORMAL_495' and nrm['normal_banks']==480 and nrm['normal_freeze_sha256']==W.FREEZE,'normal integrity absent')
 W.ck(h(old/'attempt.json',old)==W.ATT and h(old/'failure.json',old)==W.FAIL and W.load(old/'failure.json')['status']=='INTERRUPTED_NO_CLASS_RETRY','old failure or attempt changed')
 cat=W.load(catalog)['classes'];ids=[i for c in W.CLASSES for i in cat[c]['ids']]
 W.ck(len(ids)==len(set(ids))==699 and set(cat)==set(W.CLASSES) and all(re.fullmatch('[0-9a-f]{64}',i) for i in ids),'catalog identities')
 prefix=W.CLASSES[:5];suffix=W.CLASSES[5:]
 W.ck({x.name for x in old.iterdir()}==set(prefix)|{'Holder','attempt.json','failure.json'} and {x.name for x in out.iterdir()}==set(suffix)|{'recovery-event.json','suffix-index.json','recovery-resources.json'},'unexpected outputs')
 event=W.load(out/'recovery-event.json');ix=W.load(out/'suffix-index.json');new=ix['computed']
 W.ck(event['schema']==ix['schema']==W.VERSION and event['original_attempt_sha256']==W.ATT and event['old_failure_sha256']==W.FAIL and event['old_failure_retained'] is True and event['authorization_comment']==W.OWNER and event['sequence']==1 and event['first_five_recomputed'] is False and event['new_classes']==suffix and event['retained_classes']==prefix and event['entry_sha256']==W.hs(Path(__file__).with_name('recovery_worker.py')),'recovery binding')
 W.ck(event['revalidation_sha256']==W.hs(integ/'receipt.json') and event['authorization_sha256']==W.hs(integ/'authorization.json') and ix['old_attempt_sha256']==W.ATT and ix['old_failure_sha256']==W.FAIL and ix['recovery_event_sha256']==h(out/'recovery-event.json',out) and ix['original_evidence_sha256']==W.EVID and ix['labels_or_scores'] is False and ix['retained']==e['complete'] and ix['status']=='FIVE_SUFFIX_SEALS_PENDING_INDEPENDENT_TEN_CLASS_AUDIT' and ix['resource_sha256']==h(out/'recovery-resources.json',out) and set(new)==set(suffix),'suffix manifest mismatch')
 holder=old/'Holder';W.ck({p.name for p in holder.iterdir()}=={m+'.npy' for m in W.METHODS0},'old Holder was changed');W.ck(all(h(holder/(m+'.npy'),old)==e['partial_holder'][m]['sha256'] for m in W.METHODS0),'old partial changed')
 seals={};size=arrays=0
 for c in W.CLASSES:
  root=old if c in prefix else out;origin='historical_read_only' if c in prefix else 'recovery_event_1';q=root/c
  W.ck({p.name for p in q.iterdir()}=={'diagnostics.json','class-seal.json','runtime-seal.json'}|{m+'.npy' for m in W.METHODS0},'class members')
  rec=W.load(reg(q/'class-seal.json',root));rt=W.load(reg(q/'runtime-seal.json',root));hs=h(q/'class-seal.json',root);hr=h(q/'runtime-seal.json',root)
  W.ck(set(rec)=={'ids','methods','diagnostics_sha256','producer_commit_sha','freeze_sha256','source_catalog_sha256'} and rec['ids']==cat[c]['ids'] and len(rec['ids'])==len(set(rec['ids'])) and set(rec['methods'])==set(W.METHODS0) and rec['producer_commit_sha']==W.PROD and rec['freeze_sha256']==W.FREEZE and rec['source_catalog_sha256']==W.CAT,'class identity/lineage')
  W.ck(rt==dict(amendment_sha256=W.RUNTIME,class_seal_sha256=hs) and rec['diagnostics_sha256']==h(q/'diagnostics.json',root),'runtime/diagnostics')
  ref=(e['complete'] if c in prefix else new)[c];W.ck(ref=={'methods':6,'class_seal_sha256':hs,'runtime_seal_sha256':hr},'origin selection')
  for m in W.METHODS0:
   p=reg(q/(m+'.npy'),root);W.ck(rec['methods'][m]=={'path':f'{c}/{m}.npy','sha256':h(p,root)},'prediction bytes mismatch')
   arr=np.load(p,mmap_mode='r',allow_pickle=False);W.ck(arr.shape==(len(rec['ids']),12,224,224) and arr.dtype==np.float32 and all(np.isfinite(row).all() for row in arr),'shape/dtype/finite');del arr
   arrays+=1;size+=p.stat().st_size
  seals[c]=dict(origin=origin,relative_class_dir=c,class_seal_sha256=hs,runtime_seal_sha256=hr,diagnostics_sha256=rec['diagnostics_sha256'],methods=6)
 W.ck(arrays==60,'not 10x6 arrays')
 W.put(receipt,dict(schema='task023-io-recovery-dual-origin-seal-audit-v1',status='PASS_TEN_CLASS_PREDICTION_CUSTODY_ONLY',utc=W.now(),owner_authorization=W.OWNER,original_attempt_sha256=W.ATT,original_failure_sha256=W.FAIL,original_evidence_sha256=W.EVID,recovery_event_sha256=W.hs(out/'recovery-event.json'),suffix_index_sha256=W.hs(out/'suffix-index.json'),source_catalog_sha256=W.CAT,normal_freeze_sha256=W.FREEZE,producer_commit_sha=W.PROD,original_runtime_sha256=W.RUNTIME,redone_first_five=0,old_partial_files_preserved=6,original_attempts=1,separate_recovery_events=1,objects=len(ids),class_seals=seals,verified_rgb_views=8388,verified_prediction_arrays=arrays,verified_array_bytes=size,labels_masks_or_scores=False))
 print('INDEPENDENT_TEN_CLASS_CUSTODY_PASS',W.hs(receipt))
if __name__=='__main__':inspect(*(Path(p)for p in sys.argv[1:]))
