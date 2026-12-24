"""Exactly one new ViT-S prediction attempt on previously seen M2AD identities, no label argument.

Only fully sealed class boundaries may resume, under the same producer, accepted normal
freeze, immutable role catalog, job and work directory. A partial class remains evidence
and is not rerun. No historical run, scoring API or label import.
"""
import argparse
from pathlib import Path
import json
import numpy as np
from tools.task023.common import CFG,CL,METHODS,require,load,save,inside,sha,verify_normal_freeze
from tools.task023.experiment import canonical,map_class
from .policy import SharedSeenSession as Session, verify_bundle, snapshot


def verify_class(folder,c,order,binding):
    unit=inside(folder,c)
    rec=load(inside(unit,'class-seal.json'))
    require(set(rec)=={'ids','methods','diagnostics_sha256','producer_commit_sha','freeze_sha256','source_catalog_sha256'} and
            all(rec[k]==binding[k] for k in ('producer_commit_sha','freeze_sha256','source_catalog_sha256')) and
            rec['ids']==order and set(rec['methods'])==set(METHODS),'class seal binding/order/methods')
    for m in METHODS:
        x=rec['methods'][m]
        path=inside(unit,m+'.npy')
        require(set(x)=={'path','sha256'} and x['path']==f'{c}/{m}.npy' and x['sha256']==sha(path),'prediction hash changed')
        arr=np.load(path,mmap_mode='r',allow_pickle=False)
        require(arr.shape==(len(order),12,224,224) and arr.dtype==np.float32 and
                all(np.isfinite(row).all() for row in arr),'invalid sealed predictions')
        del arr
    require(sha(inside(unit,'diagnostics.json'))==rec['diagnostics_sha256'],'diagnostics hash changed')
    return {'ids':order,'methods':rec['methods']}


def entry(args):
    runtime=verify_bundle(args.amendment_sha256)
    first_resource_read=snapshot()  # admission before consuming the sole attempt
    job=canonical(args.job);root=canonical(load(job)['private_root']);folder=inside(root,'prediction',must_exist=False)
    freeze=verify_normal_freeze(inside(root,'freeze.json'),args.freeze_sha256)
    binding=dict(runtime_amendment_sha256=runtime,producer_commit_sha=freeze['producer_commit_sha'],freeze_sha256=args.freeze_sha256,
                 source_catalog_sha256=args.catalog_sha256,source_proof_sha256=args.proof_sha256,job_sha256=sha(job))
    if args.resume:
        require(folder.is_dir() and load(inside(folder,'attempt.json'))==binding and
                not (folder/'prediction-index.json').exists() and not (folder/'failure.json').exists(),
                'no eligible boundary checkpoint')
        # A partial directory or out-of-order seal is never permission to re-evaluate a class.
        present=[c for c in CL if (folder/c).exists()]
        require(present==list(CL[:len(present)]) and all((folder/c/'class-seal.json').is_file() for c in present),
                'partial or out-of-order class; retain and stop')
    else:
        folder.mkdir(exist_ok=False);save(folder/'attempt.json',binding)
    try:
        s=Session(job,'seen-rgb',seen=dict(root=str(args.rgb_root),sha256=args.catalog_sha256,
                                          proof=str(args.proof),proof_sha256=args.proof_sha256))
        require(s.proof['normal_acceptance_sha256']==args.freeze_sha256,'seen catalog not prepared under this freeze')
        net=s.net();classes={}
        for c in CL:
            q=s.folder/c;order=s.identities(c)
            if args.resume and q.exists():
                classes[c]=verify_class(folder,c,order,binding)
                require(load(inside(q,'runtime-seal.json'))==dict(amendment_sha256=runtime,class_seal_sha256=sha(q/'class-seal.json')),'class resource runtime changed');continue
            s.guard();q.mkdir(exist_ok=False)
            maps,rows,_=map_class(s,net,c,q)
            del maps
            save(q/'diagnostics.json',{'rows':rows})
            rec=dict(ids=order,methods={m:dict(path=f'{c}/{m}.npy',sha256=sha(q/(m+'.npy'))) for m in METHODS},
                     diagnostics_sha256=sha(q/'diagnostics.json'),producer_commit_sha=s.producer,
                     freeze_sha256=args.freeze_sha256,source_catalog_sha256=args.catalog_sha256)
            save(q/'class-seal.json',rec);classes[c]=verify_class(folder,c,order,binding)
            save(q/'runtime-seal.json',dict(amendment_sha256=runtime,class_seal_sha256=sha(q/'class-seal.json')))
        save(folder/'resources.json',dict(**s.resource(),admission=first_resource_read,runtime_amendment_sha256=runtime,scientific_producer_commit_sha=s.producer))
        save(folder/'prediction-index.json',dict(schema='task023-predictions-v1',
             runtime_amendment_sha256=runtime,resource_policy='task023-shared-gpu-v1',resource_receipt_sha256=sha(folder/'resources.json'),
             runtime_class_seals={c:dict(path=f'{c}/runtime-seal.json',sha256=sha(folder/c/'runtime-seal.json')) for c in CL},
             producer_commit_sha=s.producer,freeze_sha256=args.freeze_sha256,source_catalog_sha256=args.catalog_sha256,
             diagnostic_seals={c:dict(path=f'{c}/diagnostics.json',sha256=sha(folder/c/'diagnostics.json')) for c in CL},
             class_seals={c:dict(path=f'{c}/class-seal.json',sha256=sha(folder/c/'class-seal.json')) for c in CL},classes=classes))
        print('PREDICTIONS_SEALED',sha(folder/'prediction-index.json'))
    except Exception as ex:
        save(folder/'failure.json',dict(status='INTERRUPTED_NO_CLASS_RETRY',error_type=type(ex).__name__,
             message=str(ex)[:800],**binding))
        raise


def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--job',type=Path,required=True)
    a.add_argument('--rgb-root',type=Path,required=True);a.add_argument('--proof',type=Path,required=True)
    for k in ['freeze','catalog','proof']:a.add_argument('--'+k+'-sha256',required=True)
    a.add_argument('--amendment-sha256',required=True)
    a.add_argument('--resume',action='store_true');entry(a.parse_args())


if __name__=='__main__':main()
