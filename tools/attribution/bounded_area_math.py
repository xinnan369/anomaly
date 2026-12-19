"""TASK-015 frozen objectwise projection. No labels or population state."""
import numpy as np

def check(ok,msg="BLOCKED_INVARIANT"):
    if not ok: raise ValueError(msg)

def order(a,b):
    a,b=np.asarray(a),np.asarray(b)
    check(a.shape==b.shape and a.size>0 and np.isfinite(a).all() and np.isfinite(b).all())
    pi=np.lexsort((np.arange(a.size),a.ravel(),b.ravel()))[::-1]
    return pi,np.sort(a.ravel())[::-1].astype(np.float64),b.ravel()[pi].astype(np.float64)

def project(a,b,t_a,t_r,d):
    check(np.isfinite([t_a,t_r]).all() and min(t_a,t_r)>0,"BLOCKED_SCALE")
    pi,av,bv=order(a,b)
    n=len(av)
    check(isinstance(d,(int,np.integer)) and 0<=d<=n)
    z=(bv/t_r)*t_a
    check(np.isfinite(z).all(),"BLOCKED_SCALE")
    check(np.array_equal(z>t_a,bv>t_r),"BLOCKED_SCALE strict threshold")
    u=np.full(n,np.inf)
    if d<n: u[d:]=av[:n-d]
    cv=np.minimum(u,np.maximum(av,z))
    check(np.all(cv[:-1]>=cv[1:]) and np.all(cv>=av) and np.all(cv<=u))
    # Independent ordered-statistic identity for every real threshold:
    # upper count min(n, K_A+d); max count max(K_A,K_z).
    # The coordinatewise max/min of descending arrays has exactly these counts.
    # Validate via the dual bounded expression and the two independent sorted bounds.
    alt=np.where(z<av,av,np.where(z>u,u,z))
    check(np.array_equal(cv,alt))
    def scatter(v):
        out=np.empty(n,np.float64); out[pi]=v
        return out.reshape(a.shape)
    p,c=scatter(av),scatter(cv)
    ka=int((av>t_a).sum()); kz=int((bv>t_r).sum())
    kc=max(ka,min(kz,ka+d))
    f=np.zeros(n,bool); f[pi[:kc]]=True
    check(np.array_equal(c>t_a,f.reshape(a.shape)))
    check(np.array_equal(np.sort(p,axis=None),np.sort(a,axis=None)))
    check(np.all((c>t_a)|(p<=t_a)) and int((c>t_a).sum())-ka<=d)
    return p,c,pi

def prefix(pi,k,shape):
    check(0<=k<=len(pi))
    f=np.zeros(len(pi),bool); f[pi[:k]]=True
    return f.reshape(shape)

def budget(b,k):
    a=np.asarray(b).ravel()
    check(np.isfinite(a).all() and 0<=k<=a.size)
    j=a.size-k-1
    t=np.partition(a,j)[j] if j>=0 else np.nextafter(a.min(),a.dtype.type(-np.inf))
    check(np.isfinite(t) and (a>t).sum()<=k)
    return float(t)

def cuts(native_a,native_b,a,b,d):
    n=len(a)
    qa=np.quantile(native_a.reshape(n,-1),.99,axis=1,method="higher")
    qb=np.quantile(native_b.reshape(n,-1),.99,axis=1,method="higher")
    ta,tb=float(qa.max()),float(qb.max())
    k=int((a>ta).sum())
    tbcal=budget(b,k)
    peaks=b.reshape(n,-1).max(1)
    h=float(np.sort(peaks)[-2]); tr=min(tbcal,h)
    check(np.isfinite([ta,tb,tbcal,h,tr]).all() and min(ta,tb,tbcal,h,tr)>0,"BLOCKED_SCALE")
    counts=[int((project(x,y,ta,tr,d)[1]>ta).sum()) for x,y in zip(a,b)]
    return dict(A=ta,B=tb,Bcal=tbcal,h=h,R=tr,M=budget(b,sum(counts)),m=(sum(counts)-k)//n,K=k,K_C=sum(counts),M_achieved=int((b>budget(b,sum(counts))).sum())),qa,qb,peaks

def check_all_thresholds(a,b,c,ta,tr,d):
    av=np.sort(np.asarray(a,dtype=np.float64),axis=None)
    zv=np.sort((np.asarray(b,dtype=np.float64).ravel()/tr)*ta)
    cv=np.sort(np.asarray(c,dtype=np.float64),axis=None)
    n=av.size
    # At every distinct point the strict exceedance is constant up to the
    # next distinct value. Below the minimum all three counts are n.
    keys=np.union1d(np.union1d(av,zv),cv)
    ka=n-np.searchsorted(av,keys,side="right")
    kz=n-np.searchsorted(zv,keys,side="right")
    kc=n-np.searchsorted(cv,keys,side="right")
    check(np.array_equal(kc,ka+np.minimum(d,np.maximum(0,kz-ka))))
