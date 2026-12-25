"""Score-role isolation runtime, shared by synthetic and explicitly admitted real roles.
Real verification is metadata/prediction-only. No real label/score path without independent role-specific admission.
"""
from pathlib import Path
import sys,os,subprocess,json,stat,hashlib,re
import native_role_binding_v2 as role_binding
A='113edcb6381ce04bd549122426198290dc81bcb57f3d719acf266938e9e5cb6c'
WORKER='699463367330d80420b9afe4f64628acadba3ff7a973126cb07365c529715cfc'
CONTRACT='43046ec74dd38a970987db9833887145435bf110d98775ff9918dfc25e2b90c8'
FROZEN_SCORE='1003c9a9ed5f5166dacf846fa1462c6a06589c2ecf6bf1aa835406c2a2ce92f6'
NORMAL='7b721be6f516985ad17125b9bac970b5ef8be6bcee125533749aae7399df50ee'
CL=['Bird','Car','Cube','Dice','Doll','Holder','Motor','Ring','Teapot','Tube']
def h(p):
 v=hashlib.sha256()
 with Path(p).open('rb')as f:
  for b in iter(lambda:f.read(4<<20),b''):v.update(b)
 return v.hexdigest()
def hx(x):return isinstance(x,str) and re.fullmatch('[a-f0-9]{64}',x)is not None
def read(p,d):
 ck(hx(d) and h(p)==d,'pinned role document changed');return json.loads(Path(p).read_bytes())
def canonical(p):
 v=Path(p);ck(v.is_absolute() and v.resolve(strict=True)==v,'noncanonical trusted role input');return v
def real_admission(q):
 ck(q['owner_review']==6504378725 and q['delegated_review_comment']==8058375155 and q['role']!='score','wrong review scope; real score not authorized by latest review')
 pr=read(canonical(q['projection_config']),q['projection_sha256'])
 ck(pr['schema']=='task023-score-private-projection-v1' and pr['audit_sha256']==A and pr['freeze_sha256']==NORMAL and q['stage']==pr['stage'] and q['logical_state']==pr['logical_state'] and q['classes']==pr['classes'] and set(q['classes'])==set(CL) and q['normal_rel']==pr['normal_files'],'real projection differs')
 stage=canonical(q['stage']);idx=stage/'prediction'/'prediction-index.json';ck(h(idx)==pr['index_sha256'] and h(stage/'freeze.json')==NORMAL,'real projection bytes changed')
 for p in q['classes'].values():canonical(p)
 cj=read(canonical(q['actor_contract']),q['actor_contract_sha256'])
 ck(cj['role']==q['role'] and cj['scope']=='OWNER_REVIEW_GRAY_LABEL_ROLE_V2' and cj['index_sha256']==pr['index_sha256'] and cj['logical_state']==pr['logical_state'] and cj['freeze_sha256']==NORMAL and cj['audit_sha256']==A,'actor projection binding')
 old=Path(pr['logical_state'])
 ck(not (old/'labels-pack').exists() and not(old/'score').exists() and not(old/'prediction'/'prediction-index.json').exists(),'original historical namespace changed')
 if q['role'] in ('verify','labelprep'):
  ck(not(stage/'labels-pack').exists() and not(stage/'score').exists(),'real output already exists')
 if q['role']=='verify':
  ck(set(cj)=={'scope','role','index_sha256','logical_state','freeze_sha256','audit_sha256'},'verify role sees no label records')
  return
 # Independent trusted coordinator must bind a real role admission, not a self-generated synthetic token.
 gate=read(canonical(q['admission']),q['admission_sha256'])
 expected='PASS_LABEL_ROLE_ADMISSION' if q['role']=='labelprep' else 'PASS_SCORE_ROLE_ADMISSION'
 ck(gate['status']==expected and gate['owner_review']==6504378725 and gate['delegated_review_comment']==8058375155 and gate['source_format_audit_sha256']=='47dbf16451467bae2d94d3b5b6abea0a5a5e8911b7b8ddafcb7c7ba67a5cb25e' and gate['gray_derivative_sha256']==WORKER and hx(gate['gray_independent_review_sha256']) and hx(gate['native_role_admission_sha256']) and gate['root_approved_for_once'] is True and gate['prediction_audit_sha256']==A and gate['projection_sha256']==q['projection_sha256'] and gate['index_sha256']==pr['index_sha256'] and gate['derived_sha256']==WORKER and gate['native_contract_sha256']==CONTRACT and hx(gate['independent_code_review_sha256']) and hx(gate['authority_independent_review_sha256']) and gate['independent_review_signed'] is True,'separate independent real role admission absent')
 claim=read(canonical(q['single_event_claim']),q['single_event_claim_sha256'])
 ck(claim['owner_review']==6504378725 and claim['delegated_review_comment']==8058375155 and claim['role']==q['role'] and claim['attempt']==1 and claim['admission_sha256']==q['admission_sha256'] and claim['projection_sha256']==q['projection_sha256'],'single event claim')
 if q['role']=='labelprep':
  for n,k in [('label_manifest','source_manifest_sha256'),('sharing_manifest','sharing_manifest_sha256'),('key','task_key_commitment_sha256')]:
   ck(h(canonical(q[n]))==gate[k]==cj[k],'real label authority binding changed')
  role_binding.require_native_role(q,gate)
  canonical(q['label_source'])
 else:
  pack=stage/'labels-pack'
  ck(not(stage/'score').exists() and h(pack/'labels.json')==gate['label_manifest_sha256']==cj['label_manifest_sha256'] and h(pack/'proof.json')==gate['label_proof_sha256']==cj['label_proof_sha256'],'label pack changed')
  proof=read(pack/'proof.json',cj['label_proof_sha256'])
  ck(proof['status']=='PASS' and proof['prediction_index_sha256']==pr['index_sha256'],'prepared labels not eligible')
  semantics=read(canonical(q['semantic_receipt']),q['semantic_receipt_sha256'])
  ck(gate['semantic_receipt_sha256']==q['semantic_receipt_sha256']==cj['semantic_receipt_sha256'] and semantics['status']=='PASS_FROZEN_MASK_SEMANTICS' and semantics['mask_sha256_all_ten_match'] is True and semantics['label_manifest_sha256']==cj['label_manifest_sha256'] and semantics['prediction_index_sha256']==pr['index_sha256'],'independent historical pixel equality not passed')
def ck(x,m):
 if not x:raise RuntimeError(m)
def cmd(*a):
 r=subprocess.run([str(x)for x in a],capture_output=True,text=True)
 if r.returncode:raise RuntimeError('synthetic mount failed: '+str(a[0])+' '+r.stderr[:180])
def main():
 cfg=canonical(sys.argv[1]);q=read(cfg,sys.argv[2]);ck(os.getuid()==0 and os.getpid()==1,'rootless private PID namespace')
 root=canonical(q['rootfs']);mode=q['role'];ck(mode in ('verify','labelprep','score'),'role')
 ck(len(list(root.iterdir()))==0,'new empty rootfs required')
 ck(h(Path(role_binding.__file__))=='6cae445a0372d22a4bea7609bafa613a548d95a297f887efccc0dce2dc14f781','fixed outer binding helper changed')
 ck(h(canonical(q['compat_worker']))==WORKER and h(canonical(q['compat_contract']))==CONTRACT and h(Path(q['source'])/'tools/task023/score.py')==FROZEN_SCORE,'frozen or independently reviewed code changed')
 ck(h(canonical(q['actor']))==q['actor_sha256'],'actor code changed')
 if q['scope']=='SYNTHETIC_ONLY_SCORE_ROLES':
  base=canonical(q['fixture'])
  ck(cfg.parent==base and all(canonical(x).is_relative_to(base)for x in [q['stage'],q['rootfs'],q['actor'],*q['classes'].values(),q['label_source'],q['label_manifest'],q['sharing_manifest'],q['key'],q['actor_contract']]),'all mock inputs must be in one synthetic fixture')
 elif q['scope']=='OWNER_REVIEW_GRAY_LABEL_ROLE_V2':real_admission(q)
 else:raise ValueError('unknown role scope')
 cmd('mount','--make-rprivate','/');cmd('mount','-t','tmpfs','-o','nosuid,nodev,mode=0755','tmpfs',root)
 def at(p):return root/str(p).lstrip('/')
 def bind(p,t=None,w=False,dev=False):
  p=Path(p);t=at(t or p)
  if not t.parent.exists():t.parent.mkdir(parents=True,exist_ok=True)
  if not t.exists():
   if p.is_dir():t.mkdir()
   else:t.touch(exist_ok=False)
  cmd('mount','--bind',p,t)
  if not dev:cmd('mount','-o','remount,bind,'+('rw'if w else 'ro')+',nosuid,nodev',t)
 # Same minimal system libraries and tools as the accepted predictor, minus CUDA and model runtime.
 for p in ('/bin','/sbin','/lib','/lib64'):
  o=Path(p)
  if o.is_symlink():at(o).symlink_to(os.readlink(o))
  elif o.exists():at(o).mkdir(exist_ok=True)
 for p in ('/usr/lib/x86_64-linux-gnu','/usr/lib64','/usr/lib/locale','/usr/lib/git-core'):
  if Path(p).is_dir():bind(p)
 for p in ('/usr/bin/setpriv','/usr/bin/git','/usr/bin/dash','/usr/bin/uname','/usr/bin/env','/usr/bin/nproc'):
  if Path(p).is_file():bind(p)
 if Path('/usr/bin/sh').is_symlink():at('/usr/bin/sh').symlink_to(os.readlink('/usr/bin/sh'))
 for p in ('/etc/ld.so.cache','/etc/nsswitch.conf','/etc/passwd','/etc/group','/etc/os-release'):
  if Path(p).is_file():bind(p)
 for p in ('/dev/null','/dev/zero','/dev/random','/dev/urandom'):bind(p,dev=True)
 at('/proc').mkdir();cmd('mount','-t','proc','-o','nosuid,nodev,noexec','proc',at('/proc'))
 for n in ('/tmp','/dev/shm'):
  p=at(n);p.mkdir(parents=True,exist_ok=True);cmd('mount','-t','tmpfs','-o','nosuid,nodev,noexec,mode=1777','tmpfs',p)
 # Pinned public source and original approved CPU runtime only. No model weights or /dev/dxg.
 vc=Path(q['venv']);pb=Path(q['pybase']);std=pb/'lib'/'python3.11'
 for p in (vc/'pyvenv.cfg',vc/'lib/python3.11/site-packages',pb/'lib',vc/'bin/python',vc/'bin/python3',vc/'bin/python3.11',pb/'bin/python3.11',q['source']):bind(p)
 if (std/'site-packages').is_dir():
  # A fresh empty tmpfs location, masking only the unused base package directory.
  em=at('/empty-base');em.mkdir();bind(em,std/'site-packages')
 bind(q['actor'],'/actor.py');bind(q['actor_contract'],'/contract.json')
 bind(q['compat_worker'],'/compat/labelprep_shared_native_gray_v2.py');bind(q['compat_contract'],'/compat/native_shared_contract.py')
 logical=q['logical_state'];stage=Path(q['stage']);bind(stage,logical,w=mode!='verify')
 bind(stage/'prediction',logical+'/prediction')
 for c,p in q['classes'].items():bind(p,logical+'/prediction/'+c)
 for rel in q['normal_rel']:bind(stage/rel,logical+'/'+rel)
 if mode=='labelprep':
  bind(q['label_source'],'/label-authority');bind(q['key'],'/label-key');bind(q['label_manifest'],'/label-source-manifest.json');bind(q['sharing_manifest'],'/label-sharing-manifest.json')
 elif mode=='score':bind(stage/'labels-pack',logical+'/labels-pack')
 ck(not at('/dev/dxg').exists(),'GPU must be absent')
 # Restrict precisely this newly created private root mount, not the nested output mounts.
 import ctypes
 class MountAttr(ctypes.Structure):
  _fields_=[('attr_set',ctypes.c_uint64),('attr_clr',ctypes.c_uint64),('propagation',ctypes.c_uint64),('userns_fd',ctypes.c_uint64)]
 lib=ctypes.CDLL(None,use_errno=True);attrs=MountAttr(7,0,0,0)
 if lib.syscall(442,-100,os.fsencode(root),0,ctypes.byref(attrs),ctypes.sizeof(attrs))!=0:raise OSError(ctypes.get_errno(),'private root readonly restriction')
 ck(bool(os.statvfs(root).f_flag&os.ST_RDONLY),'private root remained writable')
 os.chroot(root);os.chdir('/')
 # Clean environment, no inherited files beyond private pipes. Capability drop after setup.
 env={'PATH':'/usr/bin:/bin','HOME':'/nonexistent','LANG':'C.UTF-8','PYTHONNOUSERSITE':'1','PYTHONDONTWRITEBYTECODE':'1','PYTHONPATH':q['source']+':/compat','OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','CUDA_VISIBLE_DEVICES':'','GIT_ALLOW_PROTOCOL':'','GIT_NO_LAZY_FETCH':'1','GIT_CONFIG_NOSYSTEM':'1','GIT_CONFIG_GLOBAL':'/dev/null','GIT_TERMINAL_PROMPT':'0'}
 os.execve('/usr/bin/setpriv',['setpriv','--no-new-privs','--bounding-set=-all','--inh-caps=-all','--ambient-caps=-all',q['python'],'-B','/actor.py'],env)
if __name__=='__main__':main()
