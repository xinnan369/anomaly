from pathlib import Path
import os,sys,subprocess,ctypes
assert os.getpid()==1
subprocess.run(['mount','--make-rprivate','/'],check=True)
subprocess.run(['mount','-t','proc','-o','nosuid,nodev,noexec','proc','/proc'],check=True)
assert os.readlink('/proc/self')=='1'
assert ctypes.CDLL(None,use_errno=True).prctl(4,0,0,0,0)==0
p=Path(sys.argv[1]);os.execv('/usr/bin/python3',['/usr/bin/python3','-B',str(p.parent/'namespace.py'),str(p)])
