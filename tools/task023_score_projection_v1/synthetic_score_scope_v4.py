"""Synthetic-only score-role namespace test. Does not authorize or invoke any real score or labelprep.
Uses an explicit read-only projection of small mock frozen files. Never maps real predictions, data or keys.
"""
from pathlib import Path
import sys,os,subprocess,json,stat
def ck(x,m):
 if not x:raise RuntimeError(m)
def cmd(*a):
 r=subprocess.run([str(x)for x in a],capture_output=True,text=True)
 if r.returncode:raise RuntimeError('synthetic mount failed: '+str(a[0])+' '+r.stderr[:180])
def main():
 cfg=Path(sys.argv[1]);q=json.loads(cfg.read_bytes());ck(q['scope']=='SYNTHETIC_ONLY_SCORE_ROLES' and os.getuid()==0 and os.getpid()==1,'pure synthetic rootless PID namespace')
 base=Path(q['fixture']).resolve(strict=True)
 ck(cfg.parent==base and all(Path(x).resolve(strict=True).is_relative_to(base)for x in [q['stage'],q['rootfs'],q['actor'],*q['classes'].values(),q['label_source'],q['key'],q['actor_contract']]),'all mock inputs must be in one synthetic fixture')
 root=Path(q['rootfs']);mode=q['role'];ck(mode in ('verify','labelprep','score'),'role')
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
 logical=q['logical_state'];stage=Path(q['stage']);bind(stage,logical,w=mode!='verify')
 bind(stage/'prediction',logical+'/prediction')
 for c,p in q['classes'].items():bind(p,logical+'/prediction/'+c)
 for rel in q['normal_rel']:bind(stage/rel,logical+'/'+rel)
 if mode=='labelprep':
  bind(q['label_source'],'/label-authority');bind(q['key'],'/label-key')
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
 env={'PATH':'/usr/bin:/bin','HOME':'/nonexistent','LANG':'C.UTF-8','PYTHONNOUSERSITE':'1','PYTHONDONTWRITEBYTECODE':'1','PYTHONPATH':q['source'],'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','CUDA_VISIBLE_DEVICES':'','GIT_ALLOW_PROTOCOL':'','GIT_NO_LAZY_FETCH':'1','GIT_CONFIG_NOSYSTEM':'1','GIT_CONFIG_GLOBAL':'/dev/null','GIT_TERMINAL_PROMPT':'0'}
 os.execve('/usr/bin/setpriv',['setpriv','--no-new-privs','--bounding-set=-all','--inh-caps=-all','--ambient-caps=-all',q['python'],'-B','/actor.py'],env)
if __name__=='__main__':main()
