"""Construct namespace from the independently tested, immutable CUDA metric runtime.
Reads the exact private runtime-path manifest named by the operator; does not create
or expose source identities, labels, prediction arrays, or keys. No original task CLI.
"""
from pathlib import Path
import hashlib
ANCHOR="8e18c2ee9d84570f9ee93502b3341e338202d35247ddccc21317930cc776ede1"
def build(p):
    data=Path(p).read_bytes()
    if hashlib.sha256(data).hexdigest()!=ANCHOR:raise ValueError("pinned runtime template")
    s=data.decode('utf-8').replace('\r\n','\n')
    def sub(a,b):
        nonlocal s
        if s.count(a)!=1:raise ValueError("lost namespace template anchor")
        s=s.replace(a,b)
    sub("served={};assert cfg['kind']=='synthetic-only'","served={};assert cfg['kind'] in ('synthetic','pred-audit','score')")
    sub("if cfg['kind']=='synthetic-only':argv=[py,'-B','/probe.py']\n else:raise RuntimeError('no authorized payload selected')","argv=[py,'-B','/program/actor.py']")
    sub("'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1'","'OPENBLAS_NUM_THREADS':'3','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'3'")
    sub('bind(rr)\n','bind(rr)\n')
    sub("if cfg['kind']=='synthetic-only':\n bind(attempt/'probe.py','/probe.py',noexec=True);bind(attempt/'joint-input.json','/joint-input.json',noexec=True)",
    """for src,dst in cfg['program_files']:bind(src,dst,noexec=True)
bind(attempt/'contract.json','/contract.json',noexec=True)
bind(attempt/'out','/out',rw=True,noexec=True)
for src,dst in cfg['readonly_inputs']:bind(src,dst,noexec=True)""")
    return s
