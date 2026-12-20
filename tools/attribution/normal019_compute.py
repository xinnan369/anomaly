"""Normal-only streaming derivative of phase_run.category with native B rounding."""
import time
import numpy as np
from .phase_run import (pm, phase_replay, fits, selected_maps, aligned, readout, req, HOURS)
from .fixed_area_math import transfer, budget

def category(c, ci, n, hist, design, audit, fit):
    virtual=False
    maps = {}
    errors = []
    native = hist.native(c,n)
    locked, made = {}, []
    if not fit:
        locked = {int(k):v for k,v in design[c].items()}
    b_native, a_native = [], []
    for j in range(12):
        audit.probe()
        z=hist.lights(c,j,n)
        a,b,b40,d=phase_replay(c,ci,j,z,native,hist,False)
        b=native["M2"][:,j]
        if fit:
            make = fits(c,ci,j,z,virtual)
            assert len(make)==3
            locked[j] = make
            made.append(j)
        cuts = pm.selections(*(locked[j][f] for f in ("C","H","V")),ci,j)
        light = selected_maps(z,cuts,j)
        data = aligned(z)
        f40 = data.mean(axis=(1,2))
        mm40 = f40.astype("f").reshape(n,-1)
        nd = float(abs(f40.reshape(n,-1)-b40).max())
        px40 = readout(b40,virtual)
        pd = float(abs(readout(mm40,virtual)-px40).max())
        req(nd<=2e-6 and pd<=1e-5,"BASELINE_REGRESSION","F40 vs B40 readout")
        audit.replay.append(dict(category=c,view=j,A_B=d,F40_node=nd,F40_pixel=pd))
        diag = pm.errors(data,locked[j])
        for k,m in light.items():
            diag["pixel_"+k]=((readout(m.reshape(n,-1),False).astype(float)-px40)**2).mean((1,2))
        if not fit:
            views = {"A":readout(a,virtual),"B":readout(b,virtual),"B40":px40}
            for k,m in light.items():
                views[k]=readout(m.reshape(n,-1),virtual)
            errors.append(dict(view=j, **{k:v for k,v in diag.items()},
                               M_C=((views["C20"].astype(float)-px40)**2).mean((1,2)),
                               M_B=((views["B"].astype(float)-px40)**2).mean((1,2))))
            for k,m in views.items():
                if k not in maps:
                    maps[k] = np.empty((n,12,224,224),dtype=np.float32)
                maps[k][:,j] = m
            a_native.append(a); b_native.append(b)
        else:
            errors.append(dict(view=j, **diag))
        if ci==j==0 and not virtual:
            dt=time.monotonic()-audit.t+audit.pre
            audit.estimate=audit.pre+(dt-audit.pre)*120
            audit.note(event="first_category_first_view", seconds=dt,
                       rough_upper_seconds=audit.pre+(dt-audit.pre)*120)
            req(audit.pre+(dt-audit.pre)*120<=HOURS[audit.stage]*3600,
                "RESOURCE","first-view conservative elapsed estimate exceeds cap")
    if not fit:
        maps["P"]=np.stack([transfer(x,y) for x,y in zip(maps["A"],maps["B"])])
    return maps, errors, locked, a_native, b_native
