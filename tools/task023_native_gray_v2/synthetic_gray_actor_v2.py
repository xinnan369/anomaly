"""Actor on mock score roles; uses only stand-ins."""
from pathlib import Path
import os,sys,json,hashlib,errno,stat
def ck(x,m):
 if not x:raise ValueError(m)
q=json.loads(Path('/contract.json').read_bytes());mode=q['role'];s=Path(q['logical_state']);checks={}
def yes(name,b):ck(b,name);checks[name]=True
def deny(name,action):
 try:action()
 except FileNotFoundError:checks[name]=True;return
 except PermissionError:checks[name]=True;return
 except OSError as e:
  if e.errno in (errno.EROFS,errno.EBUSY):checks[name]=True;return
 raise ValueError('unexpected permitted '+name)
def read(p):return Path(p).read_bytes()
def write(p):Path(p).open('ab').close()
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
yes('actual_private_pid',os.getpid()==1 and os.readlink('/proc/self')=='1')
yes('only_readonly_system_root',(os.statvfs('/').f_flag & os.ST_RDONLY)!=0)
yes('standard_io_private_pipes',stat.S_ISFIFO(os.fstat(1).st_mode) and stat.S_ISFIFO(os.fstat(2).st_mode) and os.readlink('/proc/self/fd/0')=='/dev/null')
status={k.strip():v.strip()for k,v in (l.split(':',1)for l in Path('/proc/self/status').read_text().splitlines() if ':' in l)}
yes('no_new_privs_and_no_caps',status['NoNewPrivs']=='1' and all(int(status[k],16)==0 for k in ('CapEff','CapPrm','CapInh','CapAmb','CapBnd')))
yes('no_gpu_device',not Path('/dev/dxg').exists() and os.environ.get('CUDA_VISIBLE_DEVICES')=='')
from tools.task023 import score,labelprep
import labelprep_shared_native_gray_v2 as amended
yes('actual_gray_derivative_import',sha(amended.__file__)=='699463367330d80420b9afe4f64628acadba3ff7a973126cb07365c529715cfc')
yes('original_slot_index_body_import_identity',amended._records.__code__.co_code==labelprep._records.__code__.co_code and amended._bind_index.__code__.co_code==labelprep._bind_index.__code__.co_code)
import numpy as np
from PIL import Image
toy=Path('/tmp/gray-native-seven.png');Image.fromarray(np.full((1024,1024),7,dtype=np.uint8)).save(toy)
r=dict(view_index=0,lamp=1,kind='mask',path=toy.name,sha256=sha(toy),bytes=toy.stat().st_size,geometry=[1024,1024])
yes('compat_actual_mock_native_gray_seven',amended._mask(Path('/tmp'),r).shape==(224,224) and bool(amended._mask(Path('/tmp'),r).all()))
try:labelprep._mask(Path('/tmp'),r)
except ValueError:yes('old_mask_guard_still_rejects_native_seven',True)
else:raise ValueError('old frozen guard was changed')
yes('frozen_scoring_and_labelprep_imports',score.SEED==420232 and score.DRAWS==10000 and labelprep.ROLE=='seen-eval-scoring-only')
yes('all_mock_origin_hashes',all(sha(s/'prediction'/c/'class-seal.json')==v for c,v in q['mock_class_seal_sha256'].items()))
yes('old_partial_excluded',not (s/'prediction'/'Holder'/'partial-only').exists())
for c in ('Bird','Holder','Tube'):
 f=s/'prediction'/c/'A.npy'
 yes('ro_mount_'+c,bool(os.statvfs(f).f_flag & os.ST_RDONLY));deny('cannot_write_'+c,lambda f=f:write(f));deny('cannot_replace_'+c,lambda f=f:f.unlink())
yes('normal_receipts_ro',all(os.statvfs(s/r).f_flag & os.ST_RDONLY for r in q['normal_rel']))
deny('index_mutation',lambda:write(s/'prediction'/'prediction-index.json'))
deny('freeze_mutation',lambda:write(s/'freeze.json'))
for name,p in q['forbidden'].items():deny('no_raw_host_path_'+name,lambda p=p:read(p))
if mode=='verify':
 deny('cannot_create_labels',(s/'labels-pack').mkdir)
 deny('cannot_create_score',(s/'score').mkdir)
 deny('key_denied',lambda:read('/label-key'))
 deny('authority_denied',lambda:read('/label-authority/authorized.mock'))
 deny('source_manifest_denied',lambda:read('/label-source-manifest.json'))
 deny('sharing_manifest_denied',lambda:read('/label-sharing-manifest.json'))
elif mode=='labelprep':
 yes('allow_only_mock_label_authority',read('/label-authority/authorized.mock')==b'independent synthetic authority')
 yes('synthetic_key_readonly',read('/label-key')==b'not-a-real-key' and bool(os.statvfs('/label-key').f_flag & os.ST_RDONLY))
 deny('authority_write_denied',lambda:write('/label-authority/authorized.mock'))
 for n,bs in [('label-source-manifest.json',b'mock independently pinned label manifest'),('label-sharing-manifest.json',b'mock independently pinned sharing sidecar')]:
  p='/'+n;yes('allow_readonly_'+n,read(p)==bs and bool(os.statvfs(p).f_flag&os.ST_RDONLY));deny('cannot_modify_'+n,lambda p=p:write(p))
 p=s/'labels-pack';p.mkdir(exist_ok=False);(p/'labels.json').write_bytes(b'synthetic label-pack only')
 yes('labelprep_private_output',read(p/'labels.json')==b'synthetic label-pack only')
else:
 yes('score_reads_prevalidated_mock_pack',read(s/'labels-pack'/'labels.json')==b'synthetic label-pack only')
 deny('score_cannot_modify_labelpack',lambda:write(s/'labels-pack'/'labels.json'))
 deny('score_no_source_authority',lambda:read('/label-authority/authorized.mock'))
 deny('score_no_task_key',lambda:read('/label-key'))
 deny('score_no_label_authority_manifest',lambda:read('/label-source-manifest.json'))
 deny('score_no_sharing_sidecar',lambda:read('/label-sharing-manifest.json'))
 p=s/'score';p.mkdir(exist_ok=False);(p/'receipt.json').write_bytes(b'synthetic score-output only')
 yes('score_private_output',read(p/'receipt.json')==b'synthetic score-output only')
print(json.dumps(dict(role=mode,status='PASS_SYNTHETIC_SCORE_ROLE',checks=checks,real_data_opened=False,real_score_attempts=0)),flush=True)
