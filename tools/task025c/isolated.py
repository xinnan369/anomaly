"""Launch fixed real fit/predict in a temporary offline Linux mount namespace.
No persistent mount, global network setting or host file-permission change.
The predictor sees its own workspace only under the private study root.
Individual truth is not an argument. Only existing external model/code assets
are allowed; OS isolation guards against accidental cross-role reads by the
frozen runner, not a hostile administrator controlling the machine.
"""
import argparse
import os
from pathlib import Path
import subprocess
import sys


def assert_role(work):
    work=Path(work).resolve()
    if sys.platform!='linux' or os.environ.get('TASK025C_BLIND_NAMESPACE')!='1':
        raise RuntimeError('real predictor requires the offline blind launcher')
    fs=subprocess.check_output(['findmnt','-n','-o','FSTYPE','--target',str(work.parent)],text=True).strip()
    opts=set(subprocess.check_output(['findmnt','-n','-o','OPTIONS','--target',str(work.parent)],text=True).strip().split(','))
    nics={line.split(':',1)[0].strip() for line in Path('/proc/net/dev').read_text().splitlines()[2:] if ':' in line}
    status={k:v.strip() for k,v in (line.split(':',1) for line in Path('/proc/self/status').read_text().splitlines() if ':' in line)}
    if (fs!='tmpfs' or 'ro' not in opts or nics!={'lo'} or not work.is_mount() or set(work.parent.iterdir())!={work}
        or status.get('NoNewPrivs')!='1' or any(int(status[k],16)!=0 for k in ('CapEff','CapPrm','CapBnd'))):
        raise RuntimeError('incomplete predictor filesystem/privilege isolation')


SH=r'''
set -eu
w=$1
shift
p=$(dirname "$w")
mount --make-rprivate /
mount -t tmpfs -o nosuid,nodev tmpfs /tmp
mkdir /tmp/task025c-work
mount --bind "$w" /tmp/task025c-work
mount -t tmpfs -o nosuid,nodev,noexec,size=8m tmpfs "$p"
mkdir "$w"
mount --bind /tmp/task025c-work "$w"
umount /tmp/task025c-work
rmdir /tmp/task025c-work
mount -t tmpfs -o remount,ro,nosuid,nodev,noexec tmpfs "$p"
unset WSL_INTEROP WSLENV http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy
export TASK025C_BLIND_NAMESPACE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 XFORMERS_DISABLED=1 PYTHONDONTWRITEBYTECODE=1
exec setpriv --no-new-privs --bounding-set=-all --inh-caps=-all --ambient-caps=-all -- "$@"
'''


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('stage',choices=('fit','predict','selftest'))
    a.add_argument('--workspace',required=True,type=Path)
    a.add_argument('--model-code',type=Path);a.add_argument('--weights',type=Path)
    v=a.parse_args();w=v.workspace.resolve(strict=True);repo=Path(__file__).resolve().parents[2]
    if not w.is_dir() or w.is_symlink() or (w.parent==Path('/')) or repo.is_relative_to(w.parent) or w.is_relative_to(repo):
        raise ValueError('expected a private study root distinct from the code checkout')
    if v.stage=='selftest':
        # This mode requires an explicit non-study fixture. Only emits a single PASS marker.
        if not (w/'R2_SYNTHETIC_ISOLATION_FIXTURE').is_file():raise ValueError('synthetic fixture required')
        child=[sys.executable,'-B','-c',"from pathlib import Path;from tools.task025c.isolated import assert_role;import sys,torch;w=Path(sys.argv[1]);assert_role(w);assert (w/'R2_SYNTHETIC_ISOLATION_FIXTURE').is_file();assert not (w.parent/'hidden-canary').exists();assert torch.cuda.is_available();assert torch.tensor([2.,3.],device='cuda').square().sum().item()==13.;print('BLIND_NAMESPACE_CUDA_KERNEL_PASS')",str(w)]
    else:
        if not (v.model_code and v.weights):raise ValueError('model arguments required')
        child=[sys.executable,'-u','-B','-m','tools.task025c.run',v.stage,'--workspace',str(w),
               '--model-code',str(v.model_code.resolve(strict=True)),'--weights',str(v.weights.resolve(strict=True))]
    os.execvp('unshare',['unshare','--user','--map-root-user','--mount','--net','--pid','--fork','--mount-proc',
                         'sh','-c',SH,'task025c-role',str(w),*child])


if __name__=='__main__':main()
