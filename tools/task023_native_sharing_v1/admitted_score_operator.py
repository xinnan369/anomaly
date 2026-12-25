"""Owner-scoped once-only labelprep/score operator; trusted custodian runs labelprep, independent scorer runs score.
No external network, GPU, prediction invocation or new scientific input access. Real roles require independent signed receipts.
"""
from pathlib import Path
import sys,json,hashlib,os,re,subprocess,datetime
A='113edcb6381ce04bd549122426198290dc81bcb57f3d719acf266938e9e5cb6c'
W='70215cb0e795885cebf0f0852cb682e6bcba7a7fae523ec900b0b171184c2aa1'
N='43046ec74dd38a970987db9833887145435bf110d98775ff9918dfc25e2b90c8'
RT='7003323a299a9c4914aee4fba445e64581decda9d3d6597f44b686ff4325e485'
ACTOR='33c9470a42a8e3950dca1442e5b5fb5d8583ee27247b6a3fa5f46399f5f46526'
REV=6504378725
def ck(x,m):
 if not x:raise ValueError(m)
def h(p):
 d=hashlib.sha256()
 with Path(p).open('rb')as f:
  for b in iter(lambda:f.read(4<<20),b''):d.update(b)
 return d.hexdigest()
def load(p):return json.loads(Path(p).read_bytes())
def put(p,o):
 with p.open('x',encoding='utf-8',newline='\n')as f:json.dump(o,f,sort_keys=True,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
def write(p,bs):
 with p.open('xb')as f:f.write(bs);f.flush();os.fsync(f.fileno())
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def launch(role,control,compat,source,venv,pybase,gate,gate_sha,published_commit,private,lane):
 ck(role in ('labelprep','score') and len(published_commit)==40 and re.fullmatch('[0-9a-f]{40}',published_commit) and h(gate)==gate_sha and not lane.exists(),'role publication and fixed gate required')
 ck(h(compat/'score_role_runtime_v1.py')==RT and h(compat/'score_real_actor_v1.py')==ACTOR and h(compat/'labelprep_shared_native_v1.py')==W and h(compat/'native_shared_contract.py')==N,'approved runtime source versions')
 g=load(gate);pfile=control/'private-projection.json';p=load(pfile);pm=h(pfile);stage=Path(p['stage']);idx=p['index_sha256']
 ck(g['owner_review']==REV and g['independent_review_signed'] is True and g['prediction_audit_sha256']==A and g['projection_sha256']==pm and g['index_sha256']==idx and g['derived_sha256']==W and g['native_contract_sha256']==N,'independent admission not bound')
 ck(g['status']==('PASS_LABEL_ROLE_ADMISSION'if role=='labelprep'else 'PASS_SCORE_ROLE_ADMISSION'),'wrong independent role gate')
 old=Path(p['logical_state']);ck(not (old/'labels-pack').exists() and not (old/'score').exists() and not(old/'prediction'/'prediction-index.json').exists(),'historical state modified')
 label_claim=control/'labelprep-attempt-claim.json';score_claim=control/'score-attempt-claim.json';claim=label_claim if role=='labelprep'else score_claim
 ck(not claim.exists() and not(stage/'score').exists(),'event already claimed; never retry')
 q=dict(scope='OWNER_REVIEW_SCORE_ROLE_V1',role=role,index_sha256=idx,logical_state=p['logical_state'],freeze_sha256=p['freeze_sha256'],audit_sha256=A)
 x=load(private)
 if role=='labelprep':
  ck(not(stage/'labels-pack').exists() and not score_claim.exists() and set(x)=={'label_source','label_manifest','sharing_manifest','key'},'custodian private input topology')
  for name,k in [('label_manifest','source_manifest_sha256'),('sharing_manifest','sharing_manifest_sha256'),('key','task_key_commitment_sha256')]:
   ck(h(x[name])==g[k],'independently pinned labeling material changed');q[k]=g[k]
 else:
  ck(label_claim.is_file() and set(x)=={'semantic_receipt'},'score has no source/key access')
  pack=stage/'labels-pack';sm=load(x['semantic_receipt'])
  ck(sm['status']=='PASS_FROZEN_MASK_SEMANTICS' and sm['mask_sha256_all_ten_match'] is True and sm['prediction_index_sha256']==idx and sm['original_labelprep_event_claim_sha256']==h(label_claim),'exact same preparation did not pass independent historical pixels')
  for name,k in [('labels.json','label_manifest_sha256'),('proof.json','label_proof_sha256')]:ck(h(pack/name)==g[k]==sm[k],'prepared labels changed');q[k]=g[k]
  ck(h(x['semantic_receipt'])==g['semantic_receipt_sha256'],'historical audit digest');q['semantic_receipt_sha256']=g['semantic_receipt_sha256']
 lane.mkdir(exist_ok=False);root=lane/'rootfs';root.mkdir();contract=lane/'actor-contract.json';put(contract,q)
 # An atomic global per-role claim in the preapproved private project control, before any actual role subprocess.
 put(claim,dict(schema='task023-score-once-claim-v1',owner_review=REV,role=role,attempt=1,utc=now(),public_code_commit=published_commit,admission_sha256=gate_sha,projection_sha256=pm,index_sha256=idx))
 cfg=dict(scope=q['scope'],role=role,owner_review=REV,projection_config=str(pfile),projection_sha256=pm,stage=p['stage'],logical_state=p['logical_state'],classes=p['classes'],normal_rel=p['normal_files'],rootfs=str(root),actor=str(compat/'score_real_actor_v1.py'),actor_sha256=ACTOR,actor_contract=str(contract),actor_contract_sha256=h(contract),compat_worker=str(compat/'labelprep_shared_native_v1.py'),compat_contract=str(compat/'native_shared_contract.py'),source=str(source),python=str(venv/'bin/python'),venv=str(venv),pybase=str(pybase),admission=str(gate),admission_sha256=gate_sha,single_event_claim=str(claim),single_event_claim_sha256=h(claim),**x)
 if role=='score':cfg['semantic_receipt_sha256']=g['semantic_receipt_sha256']
 cf=lane/'launcher.json';put(cf,cfg)
 argv=['unshare','--user','--map-root-user','--mount','--net','--pid','--fork','--kill-child','--propagation','private','/usr/bin/python3','-B',str(compat/'score_role_runtime_v1.py'),str(cf),h(cf)]
 put(lane/'started.json',dict(role=role,claim_sha256=h(claim),runtime_sha256=RT,configuration_sha256=h(cf),utc=now(),scientific_prediction_attempts_created=0,publication_commit=published_commit))
 # Pipes only, never inherited host logs. Exceptions and private paths remain local.
 with subprocess.Popen(argv,stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.PIPE,close_fds=True,cwd='/')as proc:
  put(lane/'pid.json',dict(pid=proc.pid,role=role));out,err=proc.communicate();rc=proc.returncode
 write(lane/'stdout.log',out);write(lane/'stderr.log',err)
 expected={'freeze.json','fit/receipt.json','calibration/receipt.json','development/receipt.json','probe/receipt.json','prediction/prediction-index.json'}
 actual={v.relative_to(stage).as_posix()for v in stage.rglob('*')if v.is_file()}
 permitted=lambda r:r in expected or r.startswith('labels-pack/') or (role=='score' and r.startswith('score/'))
 isolated=expected.issubset(actual) and all(permitted(r)for r in actual)
 put(lane/'terminal.json',dict(schema='task023-score-role-terminal-v1',role=role,returncode=rc,status=('EXIT_ZERO_PENDING_INDEPENDENT_REVIEW'if rc==0 and isolated else 'STOP_RETAIN_EVIDENCE_NO_RETRY'),end=now(),claim_sha256=h(claim),configuration_sha256=h(cf),stdout_sha256=h(lane/'stdout.log'),stderr_sha256=h(lane/'stderr.log'),only_role_project_output_files=isolated,new_prediction_attempts=0,auc_official_gpu_activated=False))
 print('ROLE_TERMINAL',role,rc,h(lane/'terminal.json'),flush=True);return rc if rc else (0 if isolated else 1)
if __name__=='__main__':
 a=sys.argv[1:];ck(len(a)==11,'role control compat source venv pybase independentGate gateSHA publicCommit privateInputs freshLane')
 role=a[0];control,compat,source,venv,pybase,gate=map(Path,a[1:7]);sys.exit(launch(role,control,compat,source,venv,pybase,gate,a[7],a[8],Path(a[9]),Path(a[10])))
