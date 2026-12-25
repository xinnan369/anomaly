"""Custodian-side, local-only suffix recovery operator. Flags do not start scoring.
Invocation must already use the task-private, read-only fresh physical dataset mount;
the operator itself runs unprivileged. No network calls or global mounts.
"""
from pathlib import Path
import os,sys,subprocess,shutil,json,time,datetime
import recovery_worker as W
import projection as pj
PYFILES=('wrapper.py','namespace.py','intake.py','recovery_worker.py','recovery_checks.py','projection.py','probe.py')
TOK='0a029f37d8dec3fadd7ff22d494d7f7ce80b14b931334750c2207bc513970fbe'
def blob(p):return p.read_bytes()
def canon(d):return (json.dumps(d,sort_keys=True,separators=(',',':'))+'\n').encode()
def exwrite(p,bs):
 with p.open('xb')as f:f.write(bs);f.flush();os.fsync(f.fileno())
 W.ck(p.read_bytes()==bs,'operator write readback')
def log(base,stage,**data):
 p=base/'operator-events.jsonl';b=canon(dict(utc=W.now(),stage=stage,**data))
 with p.open('ab')as f:f.write(b);f.flush();os.fsync(f.fileno())
def prep_data(base,cfg):
 # The sole outer verifier select reads opaque RGB only; private corpus neighbours are never read.
 role=Path(cfg['rgb_root']);root=Path(cfg['state']);W.ck(os.getuid()!=0 and os.statvfs(role).f_flag&os.ST_RDONLY,'require unprivileged user plus read-only fresh dataset volume')
 W.ck(shutil.disk_usage(root).free>=35*(1<<30) and shutil.disk_usage(role).free>=101*(1<<30),'preflight volume headroom')
 W.ck(W.hs(role/'catalog.json')==W.CAT and W.hs(cfg['job'])==W.JOB and W.hs(cfg['proof'])==W.PROOF,'old role or job changed')
 normal=W.load(base/'intake'/'normal.receipt.json');W.ck(normal['status']=='PASS_NORMAL_495' and normal['total_files']==495 and normal['normal_banks']==480 and normal['normal_bank_bytes']==65841008640 and normal['normal_freeze_sha256']==W.FREEZE,'normal custody absent')
 q=W.load(role/'catalog.json');n=0
 for c in W.CLASSES:
  rows=q['classes'][c]['frames']
  for i,j,k in [(0,0,0),(len(rows)-1,11,9)]:
   x=rows[i][j][k];p=role/'blobs'/(x['sha256']+'.png');W.ck(p.stat().st_size==x['bytes'] and W.hs(p)==x['sha256'],'fresh WSL opaque source no longer matches Windows validated volume');n+=1
 W.ck(n==20,'sample count')
 sm=recheck_gpu()
 return {'wsl_role_check_slots':n,'gpu_free_MiB':sm,'normal_receipt_sha256':W.hs(base/'intake'/'normal.receipt.json')}
def recheck_gpu():
 raw=subprocess.check_output(['/usr/lib/wsl/lib/nvidia-smi','--query-gpu=index,memory.total,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True,timeout=10)
 v=[s.strip()for s in raw.strip().split(',')];W.ck(len(v)==4 and all(x.isascii() and x.isdigit() for x in v) and int(v[0])==0 and int(v[1])>=int(v[2])>=4096 and 0<=int(v[3])<=100,'GPU admission');return int(v[2])
def configure(base,bundle,orig,lane,publication):
 src=W.load(orig);W.ck(src['kind']=='custodian-attested-seen-once' and src['catalog_sha256']==W.CAT and src['freeze_sha256']==W.FREEZE and src['proof_sha256']==W.PROOF and src['job_sha256']==W.JOB and src['classes']==W.CLASSES and len(src['frozen_rel'])==495,'old operator config')
 tok=base/'release'/'synthetic-token.json';W.ck(W.hs(tok)==TOK,'synthetic unit/joint token changed');t=W.load(tok);W.ck(t['status']=='SYNTHETIC_JOINT_PASS' and t['all_in_actor_checks']==100 and t['postflight_checks']==8 and t['postflight_passed'] is True,'joint runtime not accepted')
 test_digest=publication['synthetic_token_sha256'];W.ck(test_digest==TOK and publication['branch_review_number']==73 and publication['original_authorization_comment']==W.OWNER and publication['repository']=='xinnan369/anomaly','publication scope')
 for k in ['code_commit','input_gate_commit']:W.ck(isinstance(publication[k],str) and len(publication[k])==40 and set(publication[k])<=set('0123456789abcdef'),'missing remote commit')
 check=prep_data(base,src)
 # External attestation only accepted after PR verification by the owner-authorized coordinator.
 ir=base/'intake'/'receipt.json';ie=base/'intake'/'preserved-evidence.json'
 W.ck(W.hs(ie)==W.EVID and publication['intake_sha256']==W.hs(ir) and publication['normal_receipt_sha256']==check['normal_receipt_sha256'],'published inputs change')
 docs0={'authorization.json':canon(W.plan()),'receipt.json':blob(ir),'evidence.json':blob(ie)}
 W.validate_documents(W.plan(),W.load(ir),W.load(ie))
 stage=base/'recovered-state';pj.prepare(stage,src['frozen_rel'],docs0)
 lane.mkdir(mode=0o700,exist_ok=False);configs={}
 for key in ('metadata','event'):
  p=lane/key;p.mkdir(mode=0o700);(p/'rootfs').mkdir(mode=0o700)
  for n in PYFILES:
   exwrite(p/n,blob(bundle/n));(p/n).chmod(0o400)
  c=dict(src);c.update(kind='owner-attested-io-recovery-once',prior_joint_pass_path=str(tok),prior_joint_pass_sha256=TOK,original_joint_path=src['prior_joint_pass_path'],runtime_manifest=t['runtime_manifest'],recovery_state=str(stage),history_hashes={k:W.hs(stage/'history'/k)for k in docs0})
  exwrite(p/'launcher.json',canon(c));(p/'launcher.json').chmod(0o400);configs[key]=W.hs(p/'launcher.json')
 W.put(base/'operator-configured.json',dict(schema=W.VERSION,utc=W.now(),configs=configs,auth_receipt_sha256=W.hs(base/'publication.json'),stage_gate=check,scientific_recovery_started=False))
 log(base,'CONFIGURED',**check)
def restricted(base,lane,kind,mode):
 cfg=lane/kind/'launcher.json';manifest=W.load(base/'operator-configured.json')
 W.ck(W.hs(cfg)==manifest['configs'][kind] and W.hs(base/'publication.json')==manifest['auth_receipt_sha256'],'formal phase not pinned')
 cmd=['/usr/bin/unshare','--user','--map-root-user','--mount','--net','--pid','--fork','--kill-child','--propagation','private','/usr/bin/python3','-B',str(cfg.parent/'wrapper.py'),str(cfg),mode]
 o=base/(kind+'.stdout.log');err=base/(kind+'.stderr.log');log(base,kind.upper()+'_LAUNCH',gpu_free_MiB=recheck_gpu())
 with o.open('xb')as so,err.open('xb')as se:
  # The actor receives pipes, NEVER the custodian's host log descriptors. Only this host process writes those logs.
  import threading
  p=subprocess.Popen(cmd,cwd='/',stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.PIPE,close_fds=True)
  errors=[]
  def pump(src,dst):
   try:
    with src:
     for block in iter(lambda:src.read1(65536),b''):dst.write(block);dst.flush()
   except BaseException as ex:errors.append(type(ex).__name__)
  threads=[threading.Thread(target=pump,args=(stream,host_log)) for stream,host_log in [(p.stdout,so),(p.stderr,se)]]
  for t in threads:t.start()
  log(base,kind.upper()+'_STARTED',pid=p.pid)
  while True:
   try:rc=p.wait(timeout=60);break
   except subprocess.TimeoutExpired:
    folder=base/'recovered-state'/'prediction';sealed=[c for c in W.CLASSES[5:] if (folder/c/'runtime-seal.json').is_file()]
    log(base,kind.upper()+'_ACTIVE',event_exists=(folder/'recovery-event.json').is_file(),sealed_suffix=len(sealed))
  for t in threads:t.join()
  W.ck(not errors,'custodian pipe capture incomplete; stop')
 log(base,kind.upper()+'_EXIT',code=rc,stdout_sha256=W.hs(o),stderr_sha256=W.hs(err))
 W.ck(rc==0,kind+' failed; retain and stop')
 return o
def main():
 mode,b,bd,of,rl,pr_sha=sys.argv[1:];base=Path(b).resolve(strict=True);bundle=Path(bd).resolve(strict=True);orig=Path(of).resolve(strict=True);lane=Path(rl).absolute();pub=base/'publication.json'
 W.ck(W.hs(pub)==pr_sha and os.getuid()!=0 and lane.parent.is_dir(),'local authorization required');pv=W.load(pub)
 if mode=='--configure-only':
  configure(base,bundle,orig,lane,pv);return
 W.ck(mode=='--execute-bound-event' and W.hs(pub)==W.load(base/'operator-configured.json')['auth_receipt_sha256'],'invalid explicit phase')
 W.ck(not (base/'recovered-state'/'prediction').exists(),'an event has already been consumed')
 W.put(base/'operator-single-event-claim.json',dict(utc=W.now(),scope=W.VERSION,original_attempt_sha256=W.ATT,publication_sha256=pr_sha,authorization_comment=W.OWNER,scientific_event_is_created_only_by_restricted_worker=True))
 try:
  prep_data(base,W.load(orig));o=restricted(base,lane,'metadata','--verify-owner-recovery');lines=o.read_text()
  W.ck('RECOVERY_METADATA_PASS prior_attempt=1 prior_failure=retained retained_classes=5 suffix_classes=5 rgb_decoded=0' in lines and not (base/'recovered-state'/'prediction').exists(),'metadata gate not clean')
  log(base,'RESTRICTED_METADATA_ACCEPTED')
  o=restricted(base,lane,'event','--execute-owner-recovery');W.ck('SUFFIX_SEALED_PENDING_INDEPENDENT_AUDIT' in o.read_text(),'suffix index absent')
  # Different evaluator/custody process; no scoring module, labels or masks.
  cfg=W.load(orig);exe=cfg['python'];out=base/'ten-class-audit.json'
  audit=subprocess.run([exe,'-B',str(base/'release'/'audit_ten.py'),str(Path(cfg['state'])/'prediction'),str(base/'recovered-state'/'prediction'),str(Path(cfg['rgb_root'])/'catalog.json'),str(base/'recovered-state'/'history'),str(base/'intake'/'normal.receipt.json'),str(out)],stdin=subprocess.DEVNULL,close_fds=True,capture_output=True,text=True)
  W.ck(audit.returncode==0 and W.load(out)['status']=='PASS_TEN_CLASS_PREDICTION_CUSTODY_ONLY','ten-class independent audit not passed; no scoring')
  log(base,'TEN_CLASS_INDEPENDENT_AUDIT_PASSED',receipt_sha256=W.hs(out),labels_masks_scores=False)
 except BaseException as ex:
  log(base,'STOP_RETAIN_EVIDENCE_NO_RETRY',error_type=type(ex).__name__);raise
if __name__=='__main__':main()
