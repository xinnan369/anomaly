"""Audit only already sealed class predictions. No RGB, test labels or encoder access."""
import argparse, json
from pathlib import Path
import numpy as np
from . import io
from .design import CLASSES,LAMPS,PHASES,METHODS,ALL,align,require
from .predict import verify_class
def audit(state):
    from tools.attribution.miispr_math import pixels
    from tools.attribution.fixed_area_math import transfer
    from .geometry import lift,interpolate,PHASES as shifts
    code=io.frozen();normal,receipt=io.normal_guard(state,code)
    full=io.read(state/"public-prediction/complete.json"); maxerr=0.; records=0
    require(set(full["seals"])==set(CLASSES) and full["normal"]==receipt["normal_sha256"] and full["code"]==code,"incomplete test seal")
    for c in CLASSES:
        directory=state/"public-prediction"/c
        require(io.sha(directory/"seal.json")==full["seals"][c],"class seal no longer bound")
        seal=verify_class(directory,code,receipt["normal_sha256"],c);des=normal["categories"][c]["design"]
        from itertools import combinations,product
        sets={**{f"pair{j:02}":set(t) for j,t in enumerate(product(*des["pairs"]))},
              **{f"random{j:02}":set(t) for j,t in enumerate(combinations(range(1,7),3))},
              "C12":set(des["C"]),"R12":set(des["R"])}
        for row in seal["rows"]:
            with np.load(directory/row["file"],allow_pickle=False) as z:
                nodes={(l,p):z[f"n{l}{p}"] for l,p in ALL};aligned={k:align(t,k[1]) for k,t in nodes.items()}
                f=np.stack(list(aligned.values())).mean(0);np.testing.assert_allclose(z["F24"],f,atol=1e-14,rtol=0)
                ox=z["O_mean"];np.testing.assert_array_equal(pixels(ox.reshape(1,-1))[0],z["A6"])
                np.testing.assert_array_equal(transfer(z["A6"],z["B12"]),z["P12"])
                w=np.stack([(aligned[l,"O"]-aligned[l,"H"]-aligned[l,"V"]+aligned[l,"D"])/4 for l in LAMPS])
                for name,pos in sets.items():
                    g=sum(aligned[l,p] for l,p in ALL if p in (("O","D") if l in pos else ("H","V")))/12
                    delta=np.mean([v if l in pos else -v for l,v in zip(LAMPS,w)],axis=0)
                    maxerr=max(maxerr,float(np.abs(g-f-delta).max()))
                    np.testing.assert_array_equal(pixels(g.astype(np.float32).reshape(1,-1))[0],z[name])
                for method,k in (("B12",12),("B24",24)):
                    g=lift(ox).astype(float)*(6/k)
                    for j,p in enumerate(PHASES[1:]):
                        ids=sorted(des["B"][2*j:2*j+2]) if k==12 else LAMPS
                        dx,dy=shifts[j+1]
                        g+=interpolate(np.stack([nodes[l,p] for l in ids]).astype(float).sum(0),(np.arange(63)-dx)/2,(np.arange(63)-dy)/2)/k
                    np.testing.assert_array_equal(pixels(g.astype(np.float32).reshape(1,-1))[0],z[method])
                ref=z["B24"].astype(float)
                for name in seal["sealed_names"]:
                    calc=np.mean((z[name].astype(float)-ref)**2)
                    require(abs(calc-row["diagnostics"]["pixel_mse"][name])<1e-14,"archived MSE mismatch")
                records+=1
    require(records==500 and maxerr<1e-12,"mechanism coverage")
    return dict(status="SEALED_PREDICTIONS_VERIFIED",objects=records,max_Q_node_identity_error=maxerr,RGB_reads=0,label_reads=0,model_calls=0)
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--state",required=True,type=Path)
    print(json.dumps(audit(p.parse_args().state),indent=2,allow_nan=False))
