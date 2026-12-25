"""Owner-authorized TASK-023 one-event suffix recovery. This is never a new cohort attempt.
Only the original accepted engine and class writers compute predictions. No scoring API.
"""
from pathlib import Path
from datetime import datetime, timezone
import sys,json,hashlib
CLASSES=['Bird','Car','Cube','Dice','Doll','Holder','Motor','Ring','Teapot','Tube']
METHODS0=['A','B','B40','C20','P','R20']
PROD='37173f5525f5bb9803bf1966cf1b1c9630539337'
FREEZE='7b721be6f516985ad17125b9bac970b5ef8be6bcee125533749aae7399df50ee'
CAT='8ec39b50a4af341ff1c3f0f216b9738c6d017e5b936ddc2d9f7e07b6b629a1b8'
PROOF='8a9c8ee2cc885126fafcfbb0d8113bd96b60700781aa9558b56fb96451c9b7c0'
JOB='9ab919f8751c983116d2406b8837b7847c1176489c8129dd391d78ac7ebd182f'
RUNTIME='47ab7747c368a43245624c0d8a9f00cda2dc0d1a7727d9889f257afb309477c4'
ATT='9f1232ac9261369403a3793b1d793a7ac8a431e8343371191e697c829d9fc7cf'
FAIL='1121f5a20498e0774d6d8576ebad3686ed32fe56f7b28cf4c3bdd9c7f3fdfeea'
EVID='018a1c9e4f98652dab45ac3316e1a119f4cd50d726c61f91b8adcb377a4f0127'
HANDOFF='82ff0cd7ea9994895efa4f3b45c4f5ceeaed6dcc81920bb568ed38257b938302'
OWNER=8028946023
VERSION='task023-physical-io-recovery-v1'
RESUME_COUNT=1
PAST_WALL_S=24970 # conservative ceiling; charged against the same 168h scientific stage cap
def ck(x,m):
 if not x:raise ValueError(m)
def hs(p):
 h=hashlib.sha256()
 with Path(p).open('rb')as f:
  for b in iter(lambda:f.read(4<<20),b''):h.update(b)
 return h.hexdigest()
def load(p):
 def pairs(x):
  ck(len(x)==len(dict(x)),'duplicate JSON keys');return dict(x)
 return json.loads(Path(p).read_bytes(),object_pairs_hook=pairs)
def now():return datetime.now(timezone.utc).isoformat()
def put(p,data):
 with p.open('x',encoding='utf-8',newline='\n') as f:json.dump(data,f,ensure_ascii=True,sort_keys=True,indent=2,allow_nan=False);f.write('\n')
def plan():
 return dict(schema=VERSION,authorization_comment=OWNER,original_attempt_sha256=ATT,original_failure_sha256=FAIL,original_runtime_sha256=RUNTIME,retained_evidence_sha256=EVID,original_job_sha256=JOB,producer_commit_sha=PROD,normal_freeze_sha256=FREEZE,catalog_sha256=CAT,proof_sha256=PROOF,old_handoff_sha256=HANDOFF,old_failure_status='INTERRUPTED_NO_CLASS_RETRY',retained=CLASSES[:5],only_compute=CLASSES[5:],preserve_partial_holder=True,scientific_attempts_total=1,recovery_event_limit=1,labels_masks_or_scores=False,old_stage_wall_s_charged=PAST_WALL_S)
def validate_documents(a,r,e):
 ck(a==plan(),'recovery authorization differs')
 expected={'status':'PASS_POST_RECONNECT_INTAKE','schema':'task023-io-recovery-intake-v1','owner_authorization_comment':OWNER,'old_handoff_sha256':HANDOFF,'catalog_sha256':CAT,'proof_sha256':PROOF,'normal_freeze_sha256':FREEZE,'attempt_sha256':ATT,'failure_sha256':FAIL,'runtime_amendment_sha256':RUNTIME,'items':699,'views':8388,'slots':83880,'bytes_independently_reread':115286606569,'complete_history_classes':CLASSES[:5],'old_output_arrays_reread':30,'old_output_array_bytes':5057744640,'partial_holder_preserved':6,'preserved_evidence_sha256':EVID,'scientific_recovery_started':False,'labels_masks_opened':False,'sha_mismatches':0}
 ck(all(k in r and type(r[k]) is type(v) and r[k]==v for k,v in expected.items()),'intake requirements not fulfilled')
 ck(e['attempt_sha256']==ATT and e['failure_sha256']==FAIL and e['partial_is_evidence_only'] is True and set(e['complete'])==set(CLASSES[:5]) and e['complete']==r['complete_history_seals'] and set(e['partial_holder'])==set(METHODS0),'old seal/failure evidence mismatch')
 for c in CLASSES[:5]:
  one=e['complete'][c];ck(set(one)=={'class_seal_sha256','runtime_seal_sha256','methods'} and one['methods']==6 and all(isinstance(one[k],str) and len(one[k])==64 and all(z in '0123456789abcdef' for z in one[k]) for k in ('class_seal_sha256','runtime_seal_sha256')),'incomplete old class seal')
 for v in e['partial_holder'].values():ck(v['bytes']==166183040 and len(v['sha256'])==64,'old partial custody')
def process_suffix(out,b,compute,on_create=lambda:None):
 # Atomic mkdir before first scientific work; on any error retain this directory and event forever.
 out.mkdir(exist_ok=False)
 put(out/'recovery-event.json',dict(**b,started=now(),status='RECOVERY_CONSUMED',sequence=1))
 try:
  on_create();new={}
  for c in CLASSES[5:]:
   q=out/c;q.mkdir(exist_ok=False);new[c]=compute(c,q)
  return new
 except BaseException as ex:
  put(out/'recovery-failure.json',dict(status='RECOVERY_INTERRUPTED_NO_RETRY',error_type=type(ex).__name__,original_failure_sha256=FAIL,old_attempt_sha256=ATT,sequence=1))
  raise
def main(args=None):
 import os
 args=sys.argv[1:] if args is None else args
 ck(len(args)==5 and args[0] in ('--verify-recovery','--execute-owner-recovery'),'explicit recovery mode required')
 mode,job,role,proof,source=args;sys.path.insert(0,source)
 # Source, model and normal state checked by original metadata intake embedded in the private launcher.
 from tools.task023.common import CL,METHODS,inside,verify_normal_freeze,sha,save
 from tools.task023_shared_gpu_v1.predict import verify_class
 from tools.task023_shared_gpu_v1.policy import SharedSeenSession as Session,verify_bundle,snapshot
 from tools.task023.experiment import map_class
 ck(list(CL)==CLASSES and set(METHODS)==set(METHODS0),'frozen class or method order changed')
 ck(sha(job)==JOB and sha(proof)==PROOF and sha(Path(role)/'catalog.json')==CAT and verify_bundle(RUNTIME)==RUNTIME,'frozen inputs changed')
 j=load(job);root=Path(j['private_root']);out=root/'prediction';hist=root/'history'
 ck({p.name for p in hist.iterdir()}=={'authorization.json','receipt.json','evidence.json'},'unknown recovery attestation')
 ck(sha(hist/'evidence.json')==EVID,'original evidence digest mismatch')
 a=load(hist/'authorization.json');r=load(hist/'receipt.json');e=load(hist/'evidence.json')
 validate_documents(a,r,e)
 ck(not out.exists(),'recovery already consumed; no resume')
 cert=verify_normal_freeze(root/'freeze.json',FREEZE);s=Session(Path(job),'seen-rgb',seen=dict(root=role,sha256=CAT,proof=proof,proof_sha256=PROOF))
 ck(cert['producer_commit_sha']==PROD and s.producer==PROD and s.proof['normal_acceptance_sha256']==FREEZE and sum(len(s.identities(c)) for c in CL)==699 and not s.read_images and not s.enc_images,'metadata or normal binding mismatch')
 s.started-=PAST_WALL_S;s.guard();admission=snapshot()
 ck(admission['free_MiB']>=4096,'shared GPU reserve')
 ck(all(os.statvfs(p).f_flag & os.ST_RDONLY for p in (source,role,proof,job,j['weight'],j['model_source'])),'role must be read-only')
 binding=dict(producer_commit_sha=PROD,freeze_sha256=FREEZE,source_catalog_sha256=CAT)
 b=dict(schema=VERSION,authorization_comment=OWNER,original_attempt_sha256=ATT,old_failure_sha256=FAIL,old_failure_retained=True,scientific_attempts_total=1,first_five_recomputed=False,normal_freeze_sha256=FREEZE,producer_commit_sha=PROD,original_runtime_sha256=RUNTIME,source_catalog_sha256=CAT,source_proof_sha256=PROOF,job_sha256=JOB,revalidation_sha256=sha(hist/'receipt.json'),evidence_sha256=EVID,authorization_sha256=sha(hist/'authorization.json'),entry_sha256=sha(Path(__file__)),retained_classes=CLASSES[:5],new_classes=CLASSES[5:])
 print('RECOVERY_METADATA_PASS prior_attempt=1 prior_failure=retained retained_classes=5 suffix_classes=5 rgb_decoded=0 gpu_free_MiB='+str(admission['free_MiB']),flush=True)
 if mode=='--verify-recovery':return
 net=[None]
 def setup():net[0]=s.net()
 def compute(c,q):
  ck(c in CLASSES[5:],'sealed prefix may not be recomputed')
  s.guard();order=s.identities(c);maps,rows,_=map_class(s,net[0],c,q);del maps
  save(q/'diagnostics.json',{'rows':rows})
  rec=dict(ids=order,methods={m:dict(path=f'{c}/{m}.npy',sha256=sha(q/(m+'.npy'))) for m in METHODS},diagnostics_sha256=sha(q/'diagnostics.json'),producer_commit_sha=s.producer,freeze_sha256=FREEZE,source_catalog_sha256=CAT)
  save(q/'class-seal.json',rec);verify_class(out,c,order,binding)
  save(q/'runtime-seal.json',dict(amendment_sha256=RUNTIME,class_seal_sha256=sha(q/'class-seal.json')))
  v=dict(class_seal_sha256=sha(q/'class-seal.json'),runtime_seal_sha256=sha(q/'runtime-seal.json'),methods=6)
  print('RECOVERY_CLASS_SEALED '+c+' '+v['class_seal_sha256'],flush=True);return v
 new=process_suffix(out,b,compute,setup)
 save(out/'recovery-resources.json',dict(**s.resource(),admission=admission,old_stage_wall_s_included=PAST_WALL_S,scientific_producer_commit_sha=PROD,original_runtime_sha256=RUNTIME))
 save(out/'suffix-index.json',dict(schema=VERSION,**{'status':'FIVE_SUFFIX_SEALS_PENDING_INDEPENDENT_TEN_CLASS_AUDIT','recovery_event_sha256':sha(out/'recovery-event.json'),'old_attempt_sha256':ATT,'old_failure_sha256':FAIL,'original_evidence_sha256':EVID,'retained':e['complete'],'computed':new,'resource_sha256':sha(out/'recovery-resources.json'),'labels_or_scores':False}))
 print('SUFFIX_SEALED_PENDING_INDEPENDENT_AUDIT '+sha(out/'suffix-index.json'),flush=True)
if __name__=='__main__':main()
