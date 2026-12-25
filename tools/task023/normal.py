"""Offline normal-stage CLI. No argument accepts seen images/labels or a historical runner."""
import argparse
import importlib.util
import platform
from pathlib import Path
import shutil
import sys
import numpy as np
from .common import CFG,require,save
from .experiment import Session,probe,fit,normal,freezerecord
from .engine import footprint


def capability(where):
    meta=dict(python=platform.python_version(),numpy=np.__version__,platform=platform.system(),
              installed={k:(importlib.util.find_spec(k) is not None)
                         for k in ['numpy','scipy','PIL','torch','torchvision','adeval','faiss','timm','psutil']},
              disk_free_bytes=shutil.disk_usage(where).free,**footprint())
    # No subprocess with GPU side effects; no local machine/data lookup.
    meta['compute_storage_floor_bytes']=meta['bank_bytes']+meta['seen_maps_bytes']+10*(1<<30)
    meta['measured_normal_probe']='NOT_RUN'
    return meta


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('stage',choices=('capability','probe','fit','calibration','development'))
    a.add_argument('--job',type=Path);args=a.parse_args()
    if args.stage=='capability':
        import json
        print(json.dumps(capability(Path.cwd()),indent=2));return
    require(args.job is not None,'--job required')
    s=Session(args.job,args.stage);s.start()
    try:
        s.guard();net=s.net()
        f={'probe':probe,'fit':fit,'calibration':normal,'development':normal}[s.role]
        rec=f(s,net)
        save(s.folder/'receipt.json',rec)
        if rec['verdict']!='PASS':
            print(rec['verdict']);raise SystemExit(2)
        if s.role=='development': freezerecord(s)
        print(s.role,rec['verdict'])
    except Exception as ex:
        s.fail(ex);raise


if __name__=='__main__':main()
