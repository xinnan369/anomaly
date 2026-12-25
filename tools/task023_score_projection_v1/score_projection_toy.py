"""Tiny two-origin fixture for the exact frozen score.prediction_inputs, with test-only small geometry.
No real prediction, raw RGB, bitmask, key, path inventory or scoring metric is used or opened.
"""
from pathlib import Path
import tempfile,hashlib,json,sys,copy,shutil
import numpy as np
import score_shadow as P
from unittest.mock import patch
def H(s):return hashlib.sha256(s.encode()).hexdigest()
def mk(root):
 old=root/'original-shadow';new=root/'recovery-shadow'
 old.mkdir();new.mkdir();(old/'Holder').mkdir();(old/'Holder'/'partial-only').write_bytes(b'old partial')
 (old/'failure.json').write_bytes(b'old failure')
 a={'class_seals':{}}
 for i,c in enumerate(P.CL):
  q=(old if i<5 else new)/c;q.mkdir();ids=[H(c+' synthetic '+str(k))for k in range(2)]
  methods={}
  for m in sorted(P.M):
   p=q/(m+'.npy');arr=np.full((2,12,2,2),i+len(m)/100,dtype=np.float32);np.save(p,arr,allow_pickle=False);methods[m]={'path':c+'/'+m+'.npy','sha256':P.h(p)}
  P.put(q/'diagnostics.json',{'rows':[]})
  s={'producer_commit_sha':P.PROD,'freeze_sha256':P.F,'source_catalog_sha256':P.CAT,'ids':ids,'methods':methods,'diagnostics_sha256':P.h(q/'diagnostics.json')}
  P.put(q/'class-seal.json',s);P.put(q/'runtime-seal.json',{'amendment_sha256':P.RUNTIME,'class_seal_sha256':P.h(q/'class-seal.json')})
  a['class_seals'][c]={'origin':'historical_read_only' if i<5 else 'recovery_event_1','relative_class_dir':c,'methods':6,'class_seal_sha256':P.h(q/'class-seal.json'),'runtime_seal_sha256':P.h(q/'runtime-seal.json'),'diagnostics_sha256':P.h(q/'diagnostics.json')}
 return old,new,a
def run(root,source):
 sys.path.insert(0,source);from tools.task023 import score
 old,new,a=mk(root);ix,m=P.assemble(old,new,a,synthetic=True);checks=['exact_five_old_five_recovered']
 def fail(name,call):
  try:call()
  except (ValueError,FileNotFoundError):checks.append(name);return
  raise AssertionError('unexpected acceptance '+name)
 for desc,cat,key,v in [('wrong_origin','Holder','origin','historical_read_only'),('wrong_runtime_seal','Cube','runtime_seal_sha256','0'*64),('wrong_class_seal','Teapot','class_seal_sha256','0'*64)]:
  z=copy.deepcopy(a);z['class_seals'][cat][key]=v;fail(desc,lambda:P.assemble(old,new,z,synthetic=True))
 z=copy.deepcopy(a);del z['class_seals']['Doll'];fail('missing_class',lambda:P.assemble(old,new,z,synthetic=True))
 # Only tiny test bytes are copied to mimic projected file paths here. Production mounts originals, not copies.
 p=root/'score-view';p.mkdir()
 for c,l in m.items():shutil.copytree(l,p/c)
 P.put(p/'prediction-index.json',ix);ip=p/'prediction-index.json'
 calls=[]
 def rows(v,n,views):
  # Score.verify_rows tested by frozen unit tests; the tiny maps use mock diagnostic contents.
  calls.append((n,views));return []
 with patch.object(score,'class_shape',return_value=(2,12,2,2)),patch.object(score,'verified_rows',side_effect=rows):
  result,maps,_=score.prediction_inputs(ip,P.h(ip),P.F,{'producer_commit_sha':P.PROD})
  assert result==ix and sum(len(x)for x in maps.values())==60 and calls==[(2,12)]*10;checks.append('frozen_predictor_verifier_exact_60_arrays')
  z=p/'Tube'/'A.npy';before=z.read_bytes();z.write_bytes(before[:-1]);fail('frozen_verifier_rejects_changed_array',lambda:score.prediction_inputs(ip,P.h(ip),P.F,{'producer_commit_sha':P.PROD}));z.write_bytes(before)
  fail('frozen_verifier_rejects_changed_index_hash',lambda:score.prediction_inputs(ip,'0'*64,P.F,{'producer_commit_sha':P.PROD}))
  assert not (p/'Holder'/'partial-only').exists() and (old/'Holder'/'partial-only').read_bytes()==b'old partial';checks.append('old_partial_never_projected')
 P.put(root/'toy-receipt.json',dict(status='PASS_SYNTHETIC_ONLY',checks=checks,frozen_score_module_sha256=P.h(Path(score.__file__)),geometry_stub=[2,12,2,2],diagnostics_stub=True,real_prediction_or_labels_opened=False,score_attempts=0,new_scientific_predictions=0))
 print('SYNTHETIC_DUAL_ORIGIN_PASS',len(checks))
if __name__=='__main__':
 root=Path(sys.argv[1]);root.mkdir(exist_ok=False);run(root,sys.argv[2])
