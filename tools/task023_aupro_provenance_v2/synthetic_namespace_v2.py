"""Rootless task-scoped predictor runner. All private paths supplied by independently pinned config."""
import os,sys,json,subprocess,shutil,ctypes,errno,hashlib,importlib.util,stat
if ctypes.CDLL(None,use_errno=True).prctl(4,0,0,0,0)!=0:raise RuntimeError('nondumpable trusted setup required')
from pathlib import Path
cfg_path=Path(sys.argv[1]);cfg=json.loads(cfg_path.read_bytes());attempt=cfg_path.parent;root=attempt/'rootfs'
rr=Path(cfg['source']);py=cfg['python'];vc=Path(py).parents[1]
ps=cfg['psutil'];served={};assert cfg['kind']=='synthetic-only'
def load_module(name,kind,expected):
 path=Path(cfg['helpers'][kind])
 if hashlib.sha256(path.read_bytes()).hexdigest()!=expected:raise ValueError('dependency changed: '+kind)
 sp=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m);return m
def at(q):return root/str(q).lstrip('/')
def call(*args):
 z=subprocess.run([str(a) for a in args],capture_output=True,text=True)
 if z.returncode:raise RuntimeError('isolated mount op '+str(args[0])+' on '+str(args[-1])+' '+z.stderr.strip()[:240])
def bind(src,target=None,rw=False,dev=False,noexec=False):
 src=Path(src);target=Path(target or src);t=at(target)
 if target in served:return
 if not src.exists():raise RuntimeError('approved runtime input missing: '+str(src))
 t.parent.mkdir(parents=True,exist_ok=True)
 if src.is_dir():t.mkdir(exist_ok=True)
 else:
  if not t.exists():t.touch()
 call('mount','--bind',src,t)
 if not dev:call('mount','-o','remount,bind,'+('rw' if rw else 'ro')+',nosuid,nodev'+(',noexec' if noexec else ''),t)
 served[target]=str(src)
def link_or_bind(p):
 q=Path(p)
 if q.is_symlink():
  t=at(p);t.parent.mkdir(parents=True,exist_ok=True);t.symlink_to(os.readlink(p))
 elif q.exists():bind(p)
def actor_run():
 safeenv={'PATH':'/usr/lib/wsl/lib:/usr/bin:/bin','HOME':'/home/isolated','LC_ALL':'C.UTF-8','CUDA_VISIBLE_DEVICES':'0','PYTHONPATH':ps,'PYTHONNOUSERSITE':'1','PYTHONDONTWRITEBYTECODE':'1','PYTHONUNBUFFERED':'1','OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','HF_HUB_OFFLINE':'1','HF_DATASETS_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','PIP_NO_INDEX':'1','GIT_NO_LAZY_FETCH':'1','GIT_ALLOW_PROTOCOL':'','GIT_TERMINAL_PROMPT':'0','GIT_OPTIONAL_LOCKS':'0','TORCH_HOME':'/tmp/torch','TMPDIR':'/tmp','XDG_CACHE_HOME':'/tmp/cache','CUDA_CACHE_PATH':'/tmp/cuda','LD_LIBRARY_PATH':'/usr/lib/wsl/lib'}
 os.chroot(root);os.chdir(str(rr))
 null=os.open('/dev/null',os.O_RDONLY);os.dup2(null,0);os.closerange(3,1048576)
 # Capabilities are removed before actor entry. Standard installed seccomp prevents actor access
 # to process-inspection, host-signal and namespace-management interfaces not needed by inference.
 import ctypes,errno
 lib=ctypes.CDLL('libseccomp.so.2',use_errno=True); libc=ctypes.CDLL(None,use_errno=True)
 assert libc.prctl(38,1,0,0,0)==0
 lib.seccomp_init.argtypes=[ctypes.c_uint32];lib.seccomp_init.restype=ctypes.c_void_p
 lib.seccomp_syscall_resolve_name.argtypes=[ctypes.c_char_p];lib.seccomp_syscall_resolve_name.restype=ctypes.c_int
 lib.seccomp_rule_add.argtypes=[ctypes.c_void_p,ctypes.c_uint32,ctypes.c_int,ctypes.c_uint];lib.seccomp_rule_add.restype=ctypes.c_int
 lib.seccomp_load.argtypes=[ctypes.c_void_p];lib.seccomp_load.restype=ctypes.c_int
 lib.seccomp_release.argtypes=[ctypes.c_void_p];lib.seccomp_release.restype=None
 ctx=lib.seccomp_init(0x7fff0000);assert ctx
 for name in ('ptrace','process_vm_readv','process_vm_writev','pidfd_open','pidfd_getfd','pidfd_send_signal','process_madvise','process_mrelease','memfd_create','execveat','get_robust_list','sched_setaffinity','sched_setparam','sched_setscheduler','sched_setattr','setpriority','ioprio_set','reboot','kexec_load','keyctl','add_key','request_key','io_uring_setup','io_uring_register','io_uring_enter','kcmp','kill','tkill','tgkill','mount','umount2','open_tree','move_mount','mount_setattr','setns','unshare','pivot_root','chroot','open_by_handle_at','name_to_handle_at','bpf','perf_event_open','kexec_file_load','userfaultfd','fanotify_init'):
  nr=lib.seccomp_syscall_resolve_name(name.encode())
  if nr>=0:assert lib.seccomp_rule_add(ctx,0x00050000|errno.EPERM,nr,0)==0
 class ArgCmp(ctypes.Structure):_fields_=[('arg',ctypes.c_uint),('op',ctypes.c_uint),('a',ctypes.c_uint64),('b',ctypes.c_uint64)]
 lib.seccomp_rule_add_array.argtypes=[ctypes.c_void_p,ctypes.c_uint32,ctypes.c_int,ctypes.c_uint,ctypes.POINTER(ArgCmp)];lib.seccomp_rule_add_array.restype=ctypes.c_int
 for sysname,comparisons in [('socket',[(1,1)]),('socketpair',[(1,1)])]:
  number=lib.seccomp_syscall_resolve_name(sysname.encode());assert number>=0
  for comp,val in comparisons:
   t=ArgCmp(0,comp,val,0);assert lib.seccomp_rule_add_array(ctx,0x00050000|errno.EPERM,number,1,ctypes.byref(t))==0
 assert lib.seccomp_load(ctx)==0;lib.seccomp_release(ctx)
 if cfg['kind']=='synthetic-only':argv=[py,'-B','/probe.py']
 else:raise RuntimeError('no authorized payload selected')
 os.execve('/usr/bin/setpriv',['setpriv','--no-new-privs','--bounding-set=-all','--inh-caps=-all','--ambient-caps=-all',*argv],safeenv)
 
call('mount','--make-rprivate','/')
# Trusted wrapper has created a native proc in this private PID namespace and prepared its typed state FUSE.
call('mount','-t','tmpfs','-o','size=96m,mode=755,nosuid,nodev','tmpfs',root)
# No whole /usr, /lib, /sys, /dev, /mnt, user home or disk. Existing namespace denial is not overridden.
for p in ('/lib','/lib64','/bin','/sbin'):
 q=Path(p)
 if q.is_symlink():
  t=at(q);t.parent.mkdir(parents=True,exist_ok=True);t.symlink_to(os.readlink(q))
 elif q.exists():at(q).mkdir(parents=True,exist_ok=True)
for p in ('/usr/lib/x86_64-linux-gnu','/usr/lib64','/usr/lib/locale','/usr/lib/wsl/lib','/usr/lib/wsl/drivers','/usr/lib/git-core'):
 if Path(p).is_dir():bind(p)
for p in ('/usr/bin/setpriv','/usr/bin/git','/usr/bin/dash','/usr/bin/uname','/usr/bin/env','/usr/bin/nproc'):
 if Path(p).is_file():bind(p)
if Path('/usr/bin/sh').is_symlink():
 t=at('/usr/bin/sh');t.symlink_to(os.readlink('/usr/bin/sh'))
for p in ('/etc/ld.so.cache','/etc/nsswitch.conf','/etc/passwd','/etc/group','/etc/os-release'):
 if Path(p).is_file():bind(p)
for p in ('/dev/null','/dev/zero','/dev/random','/dev/urandom','/dev/dxg'):bind(p,dev=True)
for p in ('/sys/devices/system/cpu/online','/sys/devices/system/cpu/possible','/sys/devices/system/node/online'):
 if Path(p).is_file():bind(p)
# Preserve the real WSL device process ID without exposing other processes. Only this actor
# and explicit, non-sensitive kernel accounting records are projected, never host /proc as a whole.
launch_r,launch_w=os.pipe()
actor=os.fork()
if actor==0:
 os.close(launch_w)
 if os.read(launch_r,1)!=b'Y':os._exit(82)
 os.close(launch_r)
 try:actor_run()
 except BaseException as ex:
  print('synthetic actor bootstrap failed:',type(ex).__name__,str(ex)[:180],file=sys.stderr);os._exit(83)
os.close(launch_r)
pid=str(actor);pc=at('/proc');pc.mkdir(exist_ok=True);(pc/'self').touch();(pc/'thread-self').touch();(pc/pid).mkdir()
import importlib.util,hashlib
_mod=load_module('native_proc_alias','proc_alias','6717337d65c969a3e6bbd5aab597f0ff3f8206ee76257c606860ec3aa9707214');_alias=_mod.native_proc_aliases(pc,include_thread=True);_alias.__enter__()
for name in ('meminfo','cpuinfo','stat','version','uptime','loadavg','filesystems','devices','sys/kernel/osrelease','sys/vm/mmap_min_addr'):
 q=Path('/proc')/name
 if q.is_file():bind(q)
# Only this process. Its cwd/root/fds/threads are its own, never foreign PIDs.
# Expose only the actor's non-task records required by source/telemetry. No proc root, cwd, other PIDs, host mounts or inherited FDs.
inner=at('/proc')/pid
for item in ('status','stat','statm','maps','cmdline','fd'):
 bind(Path('/proc')/pid/item)
(inner/'task').mkdir();(inner/'exe').touch()
_lx=ctypes.CDLL(None,use_errno=True);df=_lx.syscall(428,-100,os.fsencode(Path('/proc')/pid/'exe'),1|os.O_CLOEXEC|0x100)
if df<0:raise OSError(ctypes.get_errno(),'native own executable link')
try:
 if not stat.S_ISLNK(os.fstat(df).st_mode):raise RuntimeError('not native own executable symlink')
 attr=_mod.MountAttr(1|2|4|8,0,0,0)
 if _lx.syscall(442,df,b'',0x1000,ctypes.byref(attr),ctypes.sizeof(attr))!=0:raise OSError(ctypes.get_errno(),'own executable link readonly')
 if _lx.syscall(429,df,b'',-100,os.fsencode(inner/'exe'),4)!=0:raise OSError(ctypes.get_errno(),'project actor-only executable link')
finally:os.close(df)
at('/__task023_comm_cache').mkdir()
for p in ('/tmp','/dev/shm'):
 at(p).mkdir(parents=True,exist_ok=True);call('mount','-t','tmpfs','-o','size=96m,mode=1777,nosuid,nodev,noexec','tmpfs',at(p))
# Dedicated packages plus base stdlib/ELF libraries, not the owner home, Conda config, repo history or other environments.
base=Path(cfg['python_base']);stdlib=base/'lib'/'python3.11';vlib=vc/'lib'/'python3.11'/'site-packages'
for x in (vc/'pyvenv.cfg',vlib,base/'lib',vc/'bin'/'python',vc/'bin'/'python3',vc/'bin'/'python3.11',base/'bin'/'python3.11',ps):
 p=Path(x);bind(p)
# The frozen environment does not inherit base site-packages. Do not expose that unused directory.
empty=attempt/'empty-base-packages';empty.mkdir(mode=0o700)
if (stdlib/'site-packages').is_dir():bind(empty,stdlib/'site-packages',noexec=True)
bind(rr)

if cfg['kind']=='synthetic-only':
 bind(attempt/'probe.py','/probe.py',noexec=True);bind(attempt/'joint-input.json','/joint-input.json',noexec=True)
# Durable files only in the one approved synthetic output directory. The namespace root and RGB are read-only.
at('/home/isolated').mkdir(parents=True,exist_ok=True)
# Restrict only the newly-created private tmpfs mount; retain explicitly designated submount properties.
import ctypes as _ct
class _MountAttr(_ct.Structure):_fields_=[('attr_set',_ct.c_uint64),('attr_clr',_ct.c_uint64),('propagation',_ct.c_uint64),('userns_fd',_ct.c_uint64)]
_l=_ct.CDLL(None,use_errno=True);_v=_MountAttr(7,0,0,0)
if _l.syscall(442,-100,os.fsencode(root),0,_ct.byref(_v),_ct.sizeof(_v))!=0:
 raise OSError(_ct.get_errno(),'cannot restrict private root mount')
if not os.statvfs(root).f_flag & os.ST_RDONLY:raise RuntimeError('private root not read-only')

from contextlib import suppress
mm=load_module('task023_thread_comm','thread_comm','a238f70e3159ab3ae30d5671c6e1aaf720a631e0a265e89a7b9ff27d7450e201')
cache=attempt/'private-cache';cache.mkdir(mode=0o700)
code=None
try:
 with mm.thread_comm_projection(actor,root,cache):
  os.write(launch_w,b'Y');os.close(launch_w);launch_w=-1
  _,st=os.waitpid(actor,0);code=os.waitstatus_to_exitcode(st)
finally:
 if launch_w>=0:
  os.close(launch_w)
  with suppress(ChildProcessError):os.waitpid(actor,0)
 _alias.__exit__(None,None,None)
 if _l.umount2(os.fsencode(root),2)!=0:raise OSError(_ct.get_errno(),'private synthetic root detach')
sys.exit(code if code is not None else 84)
