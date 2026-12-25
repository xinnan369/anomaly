"""Owner-scoped once-only labelprep/score operator; trusted custodian runs labelprep, independent scorer runs score.
No external network, GPU, prediction invocation or new scientific input access. Real roles require independent signed receipts.
"""
from pathlib import Path
import sys,json,hashlib,os,re,subprocess,datetime
import native_role_binding_v2 as role_binding
A='113edcb6381ce04bd549122426198290dc81bcb57f3d719acf266938e9e5cb6c'
W='699463367330d80420b9afe4f64628acadba3ff7a973126cb07365c529715cfc'
N='43046ec74dd38a970987db9833887145435bf110d98775ff9918dfc25e2b90c8'
RT='a869e404d8f75709effd2f5c784b59d323da282d8ea301e91180e03be5af1e51'
ACTOR='fcaec31e6d0f71bf378503d2e7315171a89ace41f744c9275892f00ffc639ea8'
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
 ck(role=='labelprep' and len(published_commit)==40 and re.fullmatch('[0-9a-f]{40}',published_commit) and h(gate)==gate_sha and not lane.exists(),'role publication and fixed gate required')
 ck(h(Path(role_binding.__file__))=='6cae445a0372d22a4bea7609bafa613a548d95a297f887efccc0dce2dc14f781','fixed outer binding helper changed')
 ck(h(compat/'gray_role_runtime_v2b.py')==RT and h(compat/'gray_real_actor_v2.py')==ACTOR and h(compat/'labelprep_shared_native_gray_v2.py')==W and h(compat/'native_shared_contract.py')==N,'approved runtime source versions')
 g=load(gate);pfile=control/'private-projection.json';p=load(pfile);pm=h(pfile);stage=Path(p['stage']);idx=p['index_sha256']
 ck(control.resolve()==stage.parents[1]/'score-shadow-control-v1' and pm=='b0168b8ab9d0aad3f94ddb95e72348813be3b4385c42a4556732e1ed3efa0f4c' and idx=='2a5d5777d487b8e045c3ab55cfed50a2aa4358709173829ae53ad0c0e8b778d1','must use original global claim namespace and exact projection')
 ck(g['owner_review']==REV and g['delegated_review_comment']==8058375155 and g['source_format_audit_sha256']=='47dbf16451467bae2d94d3b5b6abea0a5a5e8911b7b8ddafcb7c7ba67a5cb25e' and g['gray_derivative_sha256']==W and re.fullmatch('[0-9a-f]{64}',g['gray_independent_review_sha256']) and re.fullmatch('[0-9a-f]{64}',g['native_role_admission_sha256']) and g['root_approved_for_once'] is True and g['independent_review_signed'] is True and g['prediction_audit_sha256']==A and g['projection_sha256']==pm and g['index_sha256']==idx and g['derived_sha256']==W and g['native_contract_sha256']==N,'independent admission not bound')
 ck(g['status']==('PASS_LABEL_ROLE_ADMISSION'if role=='labelprep'else 'PASS_SCORE_ROLE_ADMISSION'),'wrong independent role gate')
 old=Path(p['logical_state']);ck(not (old/'labels-pack').exists() and not (old/'score').exists() and not(old/'prediction'/'prediction-index.json').exists(),'historical state modified')
 label_claim=control/'labelprep-attempt-claim.json';score_claim=control/'score-attempt-claim.json';claim=label_claim if role=='labelprep'else score_claim
 recroot=Path(p['recovered']).parent
 ck(not label_claim.exists() and not score_claim.exists() and all(not (r/n).exists()for r in (old,recroot,stage)for n in ('labels-pack','score')),'global label/score claim or output already exists; never retry')
 q=dict(scope='OWNER_REVIEW_GRAY_LABEL_ROLE_V2',role=role,index_sha256=idx,logical_state=p['logical_state'],freeze_sha256=p['freeze_sha256'],audit_sha256=A)
 x=load(private)
 if role=='labelprep':
  ck(not(stage/'labels-pack').exists() and not score_claim.exists() and set(x)=={'label_source','label_manifest','sharing_manifest','key','native_role_admission_receipt','native_role_staging_receipt','native_role_staging_terminal'},'custodian private input topology')
  role_binding.require_native_role(x,g)
  ck(h(x['native_role_admission_receipt'])==g['native_role_admission_sha256'],'independent actual role receipt changed')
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
 put(claim,dict(schema='task023-score-once-claim-v1',owner_review=REV,delegated_review_comment=8058375155,role=role,attempt=1,utc=now(),public_code_commit=published_commit,admission_sha256=gate_sha,projection_sha256=pm,index_sha256=idx))
 cfg=dict(scope=q['scope'],role=role,owner_review=REV,delegated_review_comment=8058375155,projection_config=str(pfile),projection_sha256=pm,stage=p['stage'],logical_state=p['logical_state'],classes=p['classes'],normal_rel=p['normal_files'],rootfs=str(root),actor=str(compat/'gray_real_actor_v2.py'),actor_sha256=ACTOR,actor_contract=str(contract),actor_contract_sha256=h(contract),compat_worker=str(compat/'labelprep_shared_native_gray_v2.py'),compat_contract=str(compat/'native_shared_contract.py'),source=str(source),python=str(venv/'bin/python'),venv=str(venv),pybase=str(pybase),admission=str(gate),admission_sha256=gate_sha,single_event_claim=str(claim),single_event_claim_sha256=h(claim),**x)
 if role=='score':cfg['semantic_receipt_sha256']=g['semantic_receipt_sha256']
 cf=lane/'launcher.json';put(cf,cfg)
 argv=['unshare','--user','--map-root-user','--mount','--net','--pid','--fork','--kill-child','--propagation','private','/usr/bin/python3','-B',str(compat/'gray_role_runtime_v2b.py'),str(cf),h(cf)]
 put(lane/'started.json',dict(role=role,claim_sha256=h(claim),runtime_sha256=RT,gray_derivative_sha256=W,shared_contract_sha256=N,configuration_sha256=h(cf),utc=now(),scientific_prediction_attempts_created=0,publication_commit=published_commit))
 # Pipes only, never inherited host logs. Exceptions and private paths remain local.
 with subprocess.Popen(argv,stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.PIPE,close_fds=True,cwd='/')as proc:
  put(lane/'pid.json',dict(pid=proc.pid,role=role));out,err=proc.communicate();rc=proc.returncode
 write(lane/'stdout.log',out);write(lane/'stderr.log',err)
 expected={'freeze.json','fit/receipt.json','calibration/receipt.json','development/receipt.json','probe/receipt.json','prediction/prediction-index.json'}
 actual={v.relative_to(stage).as_posix()for v in stage.rglob('*')if v.is_file()}
 permitted=lambda r:r in expected or r.startswith('labels-pack/') or (role=='score' and r.startswith('score/'))
 isolated=expected.issubset(actual) and all(permitted(r)for r in actual)
 put(lane/'terminal.json',dict(schema='task023-score-role-terminal-v1',role=role,returncode=rc,status=('EXIT_ZERO_PENDING_INDEPENDENT_REVIEW'if rc==0 and isolated else 'STOP_RETAIN_EVIDENCE_NO_RETRY'),end=now(),claim_sha256=h(claim),configuration_sha256=h(cf),stdout_sha256=h(lane/'stdout.log'),stderr_sha256=h(lane/'stderr.log'),only_role_project_output_files=isolated,new_prediction_attempts=0,labelprep_derivative_sha256=W,source_format_audit_sha256=g['source_format_audit_sha256'],auc_official_gpu_activated=False))
 print('ROLE_TERMINAL',role,rc,h(lane/'terminal.json'),flush=True);return rc if rc else (0 if isolated else 1)
if __name__=='__main__':
 a=sys.argv[1:];ck(len(a)==11,'role control compat source venv pybase independentGate gateSHA publicCommit privateInputs freshLane')
 role=a[0];control,compat,source,venv,pybase,gate=map(Path,a[1:7]);sys.exit(launch(role,control,compat,source,venv,pybase,gate,a[7],a[8],Path(a[9]),Path(a[10])))
