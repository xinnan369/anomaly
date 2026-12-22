"""TASK-021 V3 authorized normal-fit controls; no deployment algorithm changes."""
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from . import efficiency_runtime as v1
from . import efficiency_v2_runtime as v2
from . import phase_math as pm

FIRST = 0
REFS = tuple(range(1, 18)) + (1,)


def verify_refs(index):
    if tuple(index) != REFS or FIRST in index or set(index) != set(range(1, 18)):
        raise ValueError("BLOCKED_FIT_SELF or reference order")


def verify_keys(got, requested):
    if tuple(got) != tuple(requested) or len(set(got)) != len(got):
        raise ValueError("BLOCKED_BUDGET fit library order")


def error(actual, expected):
    if actual.shape != expected.shape:
        raise ValueError("BLOCKED_SHAPE fit comparison")
    delta = np.abs(actual - expected)
    if not np.isfinite(delta).all():
        raise ValueError("BLOCKED_NUMERIC nonfinite fit")
    loc = np.unravel_index(int(delta.argmax()), delta.shape)
    return dict(max_abs=float(delta[loc]), location=[int(x) for x in loc])


def metrics(lamps, truth, grid=None, truth_grid=None):
    return dict(lamp=error(lamps, truth), grid=error(
        lamps.mean(axis=-3) if grid is None else grid,
        truth.mean(axis=-3) if truth_grid is None else truth_grid))


def full_reference(z, gamma):
    # Independent expected path: both query rows are the same valid fit query.
    # Only already-fit reference feature tensors are used, never RGB or encoding.
    verify_refs(REFS)
    q = v1.unit(z[:1]).repeat(2, 1, 1, 1, 1)
    b = v1.unit(z[list(REFS)])
    d, avg = v1.match(q, b, gamma)
    return d[0], avg[0]


def probe(net, a, out, repo, commit, reuse_root):
    started = time.perf_counter()
    c, j = 'Bird', 0
    root, rows = a.rgb_root(c), a.rows('fit', c)
    gs = a.gammas(c, j)
    reuse = Path(reuse_root)
    if not v1.bank_path(reuse, j, 0).is_file():
        reuse = reuse / 'B40'
    spectra = []
    full = {}
    archive_path = a._archive_path('fit', c, f'{c}-{j}-lights.npz')
    with (out/'fit-checks.jsonl').open('x', encoding='utf-8') as log:
        checks = []
        def record(label, passed, **kw):
            row = dict(check=label, **kw, passed=bool(passed))
            log.write(json.dumps(row, allow_nan=False, separators=(',', ':'))+'\n')
            log.flush()
            checks.append(row)
            if not passed:
                raise ValueError('BLOCKED_NUMERIC V3 fit '+label)
        def clears(data):
            return all(v['max_abs'] <= v1.GRID_TOL for v in data.values())
        with np.load(archive_path, allow_pickle=False) as archive:
            for s in range(4):
                path = v1.bank_path(reuse, j, s)
                arr = np.load(path, allow_pickle=False)
                dx, dy = v1.mm.PHASES[s]
                valid = (arr.shape==(18,10,32-dy,32-dx,768) and arr.dtype==np.float16
                         and hashlib.sha256(arr.tobytes()).hexdigest()==a._design(c)[j]['bank'][s]['sha256'])
                record('historical_full_payload',valid,phase=s,bytes=path.stat().st_size)
                z=torch.from_numpy(arr).cuda()
                b=v1.unit(z)
                d, avg=v1.match(b,b,gs[s],loo=True)
                # Verify archived ordering all 18 fit specimens and ten lamps.
                m=metrics(d,archive[str(s)],avg,archive[str(s)].mean(1))
                record('historical_full18',clears(m),phase=s,**m)
                gamma_err=abs(v1.gamma(b)-gs[s])
                record('gamma',gamma_err<=1e-7,phase=s,max_abs=gamma_err)
                d2, avg2=full_reference(z,gs[s])
                full[s]=(arr,d,d2,avg2)
                spectra.append(np.stack([np.stack([pm.align(l,pm.PHASES[s]) for l in obj]) for obj in d]))
                del z,b
        choice=pm.design(np.stack(spectra,axis=2),0,j)
        record('frozen_C20',tuple((l-1,pm.PHASES.index(s)) for l,s in choice['selected'])==tuple(a.selections(c,j)['C20']))
        methods={}
        for method in ('B40','A','B','P','C20'):
            group=v2.view_plan(a,c,method)[j]
            if method in ('B40','A','B','C20'):
                p=out/method
                if method=='B40':
                    p=reuse
                    blocks=[]
                    for s,(arr,*_) in full.items():
                        f=v1.bank_path(p,j,s)
                        blocks.append(v2.Block(j,s,tuple(range(10)),arr.shape,gs[s],f.stat().st_size,v2.sha(f)))
                    encoded=0
                else:
                    p.mkdir()
                    bank,tr,_=v2.bank_view(net,root,rows,j,group)
                    blocks=v2.serialize(p,j,bank,gs)
                    encoded=sum(map(len,tr))
                    del bank
                v2.verify_library(p,blocks)
            else:
                encoded=0
            reader=v2.reader(p,blocks)
            for s,ls in enumerate(group):
                if not ls:
                    continue
                block,z=reader(j,s)
                verify_keys(block.lamps,ls)
                arr,d0,d2,avg2=full[s]
                expected=arr[:,list(ls)]
                equal=np.array_equal(z.cpu().numpy(),expected)
                record('selected_fp16_projection',equal,method=method,phase=s,lamps=list(ls))
                b=v1.unit(z)
                d,avg=v1.match(b,b,gs[s],loo=True)
                m=metrics(d,d0[:,list(ls)],avg,d0[:,list(ls)].mean(1))
                record('selected_full18',clears(m),method=method,phase=s,**m)
                q=[v2.Feature(j,s,l,x) for l,x in zip(ls,z[0])]
                verify_refs(REFS)
                act,avg=v2.actual_match(q,block,z[list(REFS)],[(j,s,l) for l in ls])
                exp=d2[list(ls)]
                em=metrics(act[0],exp,avg[0],avg2 if len(ls)==10 else exp.mean(0))
                cross=metrics(act[0],d[0])
                record('deploy_two_rows',clears(em),method=method,phase=s,lamps=list(ls),
                       **em,cross_2_vs_18_diagnostic=cross)
                del b,z,q
            methods[method]=dict(encoded=encoded,stored_bytes=sum(b.bytes for b in blocks),
                                 shared_with='B' if method=='P' else None)
    return dict(purpose='V3 layout-matched fit controls only',production=commit,**{'pass':True},
                methods=methods,checks=checks,check_count=len(checks),
                seconds=time.perf_counter()-started)
