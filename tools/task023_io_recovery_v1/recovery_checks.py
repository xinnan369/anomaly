"""Pure synthetic tests of the exact recovery scope and event API; no real source records or weights."""
import copy,tempfile,hashlib
from pathlib import Path
import recovery_worker as W
def h(b):return hashlib.sha256(b).hexdigest()
def documents():
 seals={c:dict(class_seal_sha256=h(('synthetic/class/'+c).encode()),runtime_seal_sha256=h(('synthetic/runtime/'+c).encode()),methods=6)for c in W.CLASSES[:5]}
 e=dict(attempt_sha256=W.ATT,failure_sha256=W.FAIL,partial_is_evidence_only=True,complete=seals,partial_holder={m:dict(bytes=166183040,sha256=h(('synthetic/'+m).encode()))for m in W.METHODS0})
 r=dict(status='PASS_POST_RECONNECT_INTAKE',schema='task023-io-recovery-intake-v1',owner_authorization_comment=W.OWNER,old_handoff_sha256=W.HANDOFF,catalog_sha256=W.CAT,proof_sha256=W.PROOF,normal_freeze_sha256=W.FREEZE,attempt_sha256=W.ATT,failure_sha256=W.FAIL,runtime_amendment_sha256=W.RUNTIME,items=699,views=8388,slots=83880,bytes_independently_reread=115286606569,complete_history_classes=W.CLASSES[:5],old_output_arrays_reread=30,old_output_array_bytes=5057744640,partial_holder_preserved=6,preserved_evidence_sha256=W.EVID,scientific_recovery_started=False,labels_masks_opened=False,sha_mismatches=0,complete_history_seals=copy.deepcopy(seals))
 return W.plan(),r,e
def exercise():
 a,r,e=documents();W.validate_documents(a,r,e);checks=['accepted_matching_synthetic_scope']
 def fail(name,f):
  try:f()
  except (ValueError,KeyError,FileExistsError,RuntimeError):checks.append(name);return
  raise AssertionError('unexpected pass: '+name)
 def m(index,key,val):
  docs=[copy.deepcopy(v)for v in (a,r,e)];docs[index][key]=val;return lambda:W.validate_documents(*docs)
 for i,k,v in [(0,'only_compute',W.CLASSES),(0,'authorization_comment',0),(0,'recovery_event_limit',2),(0,'labels_masks_or_scores',True),(1,'attempt_sha256','0'*64),(1,'failure_sha256','1'*64),(1,'normal_freeze_sha256','2'*64),(1,'catalog_sha256','3'*64),(1,'proof_sha256','4'*64),(1,'old_handoff_sha256','5'*64),(1,'slots',83879),(1,'bytes_independently_reread',0),(1,'old_output_arrays_reread',29),(1,'partial_holder_preserved',5),(1,'labels_masks_opened',True),(1,'sha_mismatches',1),(2,'complete',{c:v for c,v in e['complete'].items() if c!='Doll'}),(2,'partial_is_evidence_only',False),(2,'complete',{**e['complete'],'Bird':{**e['complete']['Bird'],'class_seal_sha256':'9'*64}})]:
  fail('reject_'+str(i)+'_'+k+'_'+str(len(checks)),m(i,k,v))
 with tempfile.TemporaryDirectory() as d:
  p=Path(d);history=p/'old';history.mkdir();(history/'old_failure').write_bytes(b'synthetic-failure');(history/'Holder-partial').write_bytes(b'synthetic-partial')
  for c in W.CLASSES[:5]:(history/c).write_bytes(('synthetic-seal/'+c).encode())
  hist0={x.name:h(x.read_bytes())for x in history.iterdir()};calls=[];start=[]
  def comp(c,q):calls.append(c);assert q.name==c;(q/'mock-map').write_bytes(c.encode());return c
  new=W.process_suffix(p/'event',{'synthetic':True},comp,lambda:start.append(True))
  assert list(new)==calls==W.CLASSES[5:] and len(start)==1;checks.extend(['begins_at_holder','exact_five_suffix_no_sealed_class_recomputation','one_setup_only'])
  fail('second_event_denied',lambda:W.process_suffix(p/'event',{},comp));assert calls==W.CLASSES[5:]
  assert not (p/'event'/'attempt.json').exists() and not (p/'event'/'prediction-index.json').exists() and (p/'event'/'recovery-event.json').is_file();checks.append('no_new_scientific_attempt_or_full_index')
  def bad(c,q):raise RuntimeError('synthetic interruption')
  fail('interruption_recorded',lambda:W.process_suffix(p/'interrupted',{},bad));old=(p/'interrupted'/'recovery-failure.json').read_bytes();fail('failed_recovery_cannot_retry',lambda:W.process_suffix(p/'interrupted',{},comp));assert (p/'interrupted'/'recovery-failure.json').read_bytes()==old;checks.append('failure_retained')
  assert {x.name:h(x.read_bytes())for x in history.iterdir()}==hist0;checks.append('prefix_failure_partial_unchanged')
 return checks
if __name__=='__main__':
 import json;print(json.dumps(exercise()))
