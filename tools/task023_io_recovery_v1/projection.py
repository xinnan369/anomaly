"""Private namespace typed normal input projection on separate output storage.
No scientific training, score import, identity exposure, or change to frozen isolation helpers.
"""
from pathlib import Path
import os,json,stat,hashlib,subprocess
import recovery_worker as W
def regular(p):
 p=Path(p)
 if p.resolve(strict=True)!=p or not stat.S_ISREG(p.lstat().st_mode):raise ValueError('noncanonical input file')
 return p
def directory(p):
 p=Path(p)
 if p.resolve(strict=True)!=p or not stat.S_ISDIR(p.lstat().st_mode):raise ValueError('noncanonical directory')
 return p
def history_dir(stage,rels):
 stage=directory(stage);assert not (stage/'prediction').exists()
 expected=set(rels)|{'history/authorization.json','history/receipt.json','history/evidence.json'}
 observed={p.relative_to(stage).as_posix() for p in stage.rglob('*') if not p.is_dir()};W.ck(observed==expected,'wrong recovery projected file set')
 for rel in rels:W.ck(regular(stage/rel).stat().st_size==0,'frozen projection must begin with empty placeholders')
 return stage/'history'
def prepare(stage,rels,docs):
 stage.mkdir(exist_ok=False,parents=False)
 for rel in rels:
  p=stage/rel;p.parent.mkdir(parents=True,exist_ok=True)
  with p.open('xb'):pass
 hist=stage/'history';hist.mkdir()
 for name,bs in docs.items():
  with (hist/name).open('xb') as f:f.write(bs)
def check_artifacts(q):
 # Real historical state is visible to this trusted verifier only, not to the scientific predictor.
 old=directory(Path(q['state'])/'prediction');m=set(W.METHODS0);prefix=W.CLASSES[:5]
 W.ck({p.name for p in old.iterdir()}==set(prefix)|{'Holder','attempt.json','failure.json'},'prior outputs no longer pinned')
 W.ck(W.hs(regular(old/'attempt.json'))==W.ATT and W.hs(regular(old/'failure.json'))==W.FAIL and W.load(old/'failure.json')['status']=='INTERRUPTED_NO_CLASS_RETRY','historical attempt/failure mismatch')
 e=W.load(Path(q['recovery_state'])/'history'/'evidence.json')
 for c in prefix:
  x=directory(old/c);W.ck({p.name for p in x.iterdir()}=={a+'.npy' for a in m}|{'diagnostics.json','class-seal.json','runtime-seal.json'},'retained class members changed')
  W.ck(W.hs(regular(x/'class-seal.json'))==e['complete'][c]['class_seal_sha256'] and W.hs(regular(x/'runtime-seal.json'))==e['complete'][c]['runtime_seal_sha256'],'retained class seal changed')
  rec=W.load(x/'class-seal.json');rt=W.load(x/'runtime-seal.json')
  W.ck(rt=={'amendment_sha256':W.RUNTIME,'class_seal_sha256':e['complete'][c]['class_seal_sha256']} and rec['producer_commit_sha']==W.PROD and rec['freeze_sha256']==W.FREEZE and rec['source_catalog_sha256']==W.CAT,'retained science changed')
  W.ck(W.hs(regular(x/'diagnostics.json'))==rec['diagnostics_sha256'] and all(W.hs(regular(x/(a+'.npy')))==rec['methods'][a]['sha256'] for a in m),'retained map/diagnostic changed')
 x=directory(old/'Holder');W.ck({p.name for p in x.iterdir()}=={a+'.npy' for a in m},'old Holder must remain partial and unsealed')
 for a in m:
  f=regular(x/(a+'.npy'));W.ck(f.stat().st_size==e['partial_holder'][a]['bytes'] and W.hs(f)==e['partial_holder'][a]['sha256'],'partial evidence changed')
def pre(q,cf,rels):
 stage=directory(q['recovery_state']);old=directory(q['state']);W.ck(not old.is_relative_to(stage) and not stage.is_relative_to(old) and old.stat().st_dev==stage.stat().st_dev,'recovery state must be separate on the same accepted volume')
 hist=history_dir(stage,rels)
 for key,name in [('worker','recovery_worker.py'),('projection','projection.py'),('unit','recovery_checks.py')]:
  W.ck(W.hs(regular(cf.parent/name))==q['runtime_manifest'][key],'recovery module not authenticated')
 W.ck(set(q['history_hashes'])=={'authorization.json','evidence.json','receipt.json'} and all(W.hs(regular(hist/k))==v for k,v in q['history_hashes'].items()),'history receipts changed')
 if q['kind']!='synthetic-only':
  W.ck(q['kind']=='owner-attested-io-recovery-once' and q['history_hashes']['evidence.json']==W.EVID,'bad recovery mode')
  W.validate_documents(*(W.load(hist/n) for n in ['authorization.json','receipt.json','evidence.json']))
  orig=regular(q['original_joint_path']); W.ck(W.hs(orig)=='9c058cc0e76d3d88e46e81e3cda458aaad1662eec833849b3e62bda9e6fd4d3e' and W.load(orig)['status']=='SYNTHETIC_JOINT_PASS','prior original joint receipt changed')
  token=W.load(q['prior_joint_pass_path']);W.ck(token.get('status')=='SYNTHETIC_JOINT_PASS' and token.get('recovery_scope_checks',0)>=25 and token.get('legacy_joint_checks',0)>=69 and token.get('postflight_passed') is True,'missing recovery canary evidence')
  check_artifacts(q)
 for rel in rels:
  src=regular(old/rel);dst=regular(stage/rel)
  subprocess.run(['mount','--bind',str(src),str(dst)],check=True,stdout=subprocess.DEVNULL)
  subprocess.run(['mount','-o','remount,bind,ro,nosuid,nodev,noexec',str(dst)],check=True,stdout=subprocess.DEVNULL)
  W.ck(os.statvfs(dst).f_flag & os.ST_RDONLY and os.path.samestat(src.stat(),dst.stat()),'typed normal input projection mismatch')
 return [*rels,'history/authorization.json','history/evidence.json','history/receipt.json']
