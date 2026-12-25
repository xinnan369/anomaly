"""Read-only independent audit. Synthetic by default; --public additionally verifies published bundle."""
import argparse,json
from pathlib import Path
from itertools import combinations,product
import numpy as np
from . import io,statistics as st
from .design import CLASSES,EDGES,LAMPS,balanced,cut,make,paircost,paired,q,require,w_effect
def synthetic():
    r=np.random.Generator(np.random.PCG64(22023)); a=r.normal(size=(5,6,4,7,9))
    w=(a[:,:,0]-a[:,:,1]-a[:,:,2]+a[:,:,3])/4
    ds={e:float(np.mean((w[:,e[0]-1]-w[:,e[1]-1])**2)) for e in EDGES}
    des=make(CLASSES[0],ds); px=tuple(map(tuple,des["pairs"])); f=a.mean((1,2))
    err=0.; qs={}
    for pos in combinations(range(1,7),3):
        choice=[a[:,i-1,j] for i in range(1,7) for j in ((0,3) if i in pos else (1,2))]
        direct=float(np.mean((np.mean(choice,0)-f)**2));qs[pos]=direct
        err=max(err,abs(direct-q(ds,pos)))
    er=abs(np.mean(list(qs.values()))-sum(ds.values())/180)
    ec=abs(np.mean([qs[tuple(sorted(g))] for g in product(*px)])-sum(ds[e] for e in px)/36)
    require(max(err,er,ec)<1e-12,"design identity")
    # Independent AP via grouped descending unique thresholds, including all-tie and zero positives.
    maxap=0;cells=0
    for _ in range(50):
        z=r.integers(0,5,(6,3,4)).astype(np.float32);m=r.integers(0,2,z.shape).astype(bool)
        W=r.multinomial(6,[1/6]*6,12);av=st.ap(z,m,W)
        for t,wt in zip(av,W):
            den=sum(int(n)*g.sum() for n,g in zip(wt,m))
            if not den:continue
            val=0.
            for k in np.unique(z[m]):
                inc=sum(int(n)*((a==k)&g).sum() for n,a,g in zip(wt,z,m))
                tp=sum(int(n)*((a>=k)&g).sum() for n,a,g in zip(wt,z,m))
                det=sum(int(n)*(a>=k).sum() for n,a in zip(wt,z))
                if det:val+=inc*tp/(det*den)
            maxap=max(maxap,abs(val-t));cells+=1
    require(maxap<1e-12,"grouped weighted AP")
    return dict(status="PASS_SYNTHETIC_ONLY",synthetic=True,perfect_matchings=15,directions_paired=8,directions_balanced=20,
        max_Q_residual=float(err),mean_paired_residual=float(ec),mean_balanced_residual=float(er),
        independently_weighted_AP_cells=cells,max_AP_residual=float(maxap),real_test_files_read=0)
def public():
    paths=io.read(io.RESULT/"bundle.json")
    for e,h in paths["files"].items():require(io.sha(io.below(io.ROOT,*Path(e).parts))==h,"public bundle SHA mismatch: "+e)
    s=io.read(io.RESULT/"status.json")
    require(s["test_objects_scored"]==s["test_objects_predicted"]==s["real_query_encodings"]==0 and s["status"]=="BLOCKED_ASSET","incorrect unavailable disposition")
    require(len(s["class_coverage"])==10 and all(z["real_pixel_AP"] is None for z in s["class_coverage"]),"synthetic presented as real")
    require(io.git("rev-parse",io.read(io.RESULT/"freeze.json")["protocol_commit"]+"^")==io.BASE,"base mismatch")
    return {"verified_files":len(paths["files"]),"real_coverage":"0/10; 0/500","status":"PUBLIC_BUNDLE_VERIFIED"}
def main(argv=None):
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("--public",action="store_true");opt=a.parse_args(argv)
    print(json.dumps({"synthetic":synthetic(),**({"public":public()} if opt.public else {})},indent=2,allow_nan=False))
if __name__=="__main__":main()
