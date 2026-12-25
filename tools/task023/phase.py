"""TASK-023 common-kernel design, selected-node reads and normal risk. FP64 math, FP32 maps."""
from dataclasses import dataclass
from itertools import combinations, product
import numpy as np
from scipy import ndimage
from tools.attribution import phase_math as pm
from tools.attribution import phase_stats as ps
from .common import PHASES, require


@dataclass(frozen=True)
class Native:
    category: str
    view: int
    lamp: int
    phase: str
    grid: np.ndarray


class Access:
    """Expose typed, explicitly selected keys only. Truth/labels never part of a slice."""
    def __init__(self, source, allowed, cat, view):
        self.source,self.allowed,self.cat,self.view=source,tuple(allowed),cat,view
        require(len(self.allowed)==len(set(self.allowed)), 'duplicate selected keys')
        self.used=[]
    def __getitem__(self,key):
        require(key in self.allowed and key not in self.used,'unselected/repeated key')
        obj=self.source[key]
        require((obj.category,obj.view,obj.lamp,obj.phase)==(self.cat,self.view,*key),'wrong class/view/lamp/phase')
        dy,dx=pm.SHIFTS[key[1]]
        x=np.asarray(obj.grid)
        require(x.shape==(32-dy,32-dx) and x.dtype==np.float32 and np.isfinite(x).all(),'native grid shape/dtype')
        self.used.append(key)
        return x
    def closed(self):
        require(set(self.used)==set(self.allowed),'missing selected keys')


def aligned(z):
    # one fit or query specimen, one view; no mask/label field
    return np.stack([[pm.align(z[l,p],p) for p in PHASES] for l in pm.LAMPS])


def orientation_diagnostics(w,pairs):
    """Finite-support variation at fixed data, distinct from specimen bootstrap."""
    w=np.asarray(w,dtype=np.float64).reshape(10,-1)
    g=w@w.T/w.shape[1];exactc=sum(np.mean((w[i-1]-w[j-1])**2) for i,j in pairs)/100
    exactr=sum(np.mean((w[i-1]-w[j-1])**2) for i,j in pm.EDGES)/900
    m=np.zeros((32,10));random=np.full((252,10),-1.0)
    for k,sign in enumerate(product([-1,1],repeat=5)):
        for (i,j),v in zip(pairs,sign,strict=True):m[k,i-1]=v;m[k,j-1]=-v
    for k,ix in enumerate(combinations(range(10),5)):random[k,list(ix)]=1
    vec=lambda h: np.maximum(np.einsum('ij,ij->i',h@g,h)/100,0)
    c,r=vec(m),vec(random)
    require(np.allclose([c.mean(),r.mean()],[exactc,exactr],atol=1e-12,rtol=1e-9),
            'finite-support vs pair expectation')
    return dict(E_C=float(exactc),E_R=float(exactr),**{'dir_'+k+'_'+label:float(f(x))
           for k,x in [('C',c),('R',r)] for label,f in [('min',np.min),('max',np.max),('sd',np.std)]})


def make_design(fit, ci, j):
    a=np.asarray(fit,dtype=np.float64)
    require(a.ndim==5 and a.shape[:3]==(18,10,4),'fit contains 18 normal LOO objects')
    pars=pm.design(a,ci,j,'C')
    rows=pm.selections(pars,pars,pars,ci,j)
    pars['random_selected']=rows['R20']
    # Audit all 32/252 signs, independent of edge-cost minimization.
    w=pm._effect(a,'C').transpose(1,0,2,3).reshape(10,-1)
    g=w@w.T/w.shape[1]
    d=np.diag(g)[:,None]+np.diag(g)[None,:]-2*g
    cp=[]
    for signs in product([-1,1],repeat=5):
        v=np.zeros(10)
        for (i,k),s in zip(pars['pairs'],signs,strict=True):
            v[i-1]=s;v[k-1]=-s
        cp.append(float(v@g@v/100))
    rp=[]
    for picked in combinations(range(10),5):
        v=np.full(10,-1.0); v[list(picked)]=1
        rp.append(float(v@g@v/100))
    exactc=sum(d[i-1,k-1] for i,k in pars['pairs'])/100
    exactr=np.triu(d,1).sum()/900
    require(np.allclose([np.mean(cp),np.mean(rp)],[exactc,exactr],atol=1e-12,rtol=1e-9),
            'exhaustive sign expectation')
    pars['fit_orientation']={k:{'n':len(x),'min':min(x),'mean':float(np.mean(x)),'max':max(x)}
                             for k,x in [('C32',cp),('R252',rp)]}
    return pars


def lift(x):
    x=np.asarray(x); b=np.empty((63,63),x.dtype)
    b[::2,::2]=x; b[::2,1::2]=(x[:,1:]+x[:,:-1])*0.5
    b[1::2,:]=(b[:-1:2,:]+b[2::2,:])*0.5
    return b


def native(method,source,cat,j,groups,par,anchor):
    """anchor is the O-phase matching kernel's 10-lamp FP32 device mean; only A/B/B40 use it."""
    if method in ('C20','R20'):
        selected=tuple(map(tuple,par['selected' if method=='C20' else 'random_selected']))
        a=Access(source,selected,cat,j)
        val=pm.score(a,selected);a.closed()
        return val
    require(method in ('A','B','B40'),'unsupported method')
    gl={p:(groups[p] if method=='B' else pm.LAMPS) for p in PHASES[1:]}
    all_o=[(l,'O') for l in pm.LAMPS]
    extra=[] if method=='A' else [(l,p) for p in PHASES[1:] for l in gl[p]]
    a=Access(source,all_o+extra,cat,j)
    bases=np.stack([a[key] for key in all_o])
    require(np.asarray(anchor).shape==(32,32) and np.asarray(anchor).dtype==np.float32 and
            np.max(np.abs(bases.mean(axis=0,dtype=np.float64)-anchor))<=2e-6,'O mean regression')
    if method=='A':
        a.closed()
        return anchor
    n=len(all_o+extra)
    require(n==(20 if method=='B' else 40),'query budget')
    z=lift(anchor).astype(np.float64)*(10/n)
    for p in PHASES[1:]:
        # Preserve archival phase-wise grouped sum / n and native rounding order.
        z+=pm.align(np.stack([a[l,p] for l in gl[p]]).astype(np.float64).sum(0),p)/n
    a.closed()
    return z.astype(np.float32)


def transfer(a,b):
    require(a.shape==b.shape and np.isfinite(a).all() and np.isfinite(b).all(),'P input')
    # Primary rank: B, secondary A, final original C-order index (stable).
    perm=np.lexsort((a.ravel(),b.ravel()))
    p=np.empty(a.size,dtype=a.dtype);p[perm]=np.sort(a,axis=None)
    return p.reshape(a.shape)


def budget(x,k):
    x=np.asarray(x);a=x.ravel();require(0<=k<=a.size and a.size>0 and np.isfinite(a).all(),'K')
    i=a.size-k-1
    t=np.partition(a,i)[i] if i>=0 else np.nextafter(a.min(),-np.inf,dtype=x.dtype)
    require(np.isfinite(t) and (a>t).sum()<=k,'nonfinite threshold')
    return float(t)


def normal_cuts(native_q99,maps):
    require({k for k in native_q99}=={'A','B'} and all(len(z)==6 for z in native_q99.values()),'native P99')
    cuts={k:float(np.max(vals)) for k,vals in native_q99.items()}
    cuts['P']=cuts['A'];k=int((maps['A']>cuts['A']).sum())
    for method in ('Bcal','C20','R20','B40'):
        cuts[method]=budget(maps['B' if method=='Bcal' else method],k)
    require(int((maps['P']>cuts['P']).sum())==k,'P strict area identity')
    return cuts,k


def object_risk(x,cut):
    require(np.isfinite(x).all() and np.isfinite(cut),'development finite')
    rows=[]
    for obj in x:
        mask=obj>cut;domains=0;maximum=0;edges=0
        for v in mask:
            labels,n=ndimage.label(v,structure=np.ones((3,3),bool));domains+=n
            maximum=max(maximum,int(np.bincount(labels[v],minlength=1).max(initial=0)))
            edges+=int(v[0].sum()+v[-1].sum()+v[1:-1,0].sum()+v[1:-1,-1].sum())
        rows.append(dict(area=int(mask.sum()),pixels=int(mask.size),objects=int(mask.any()),domains=int(domains),
                         max_domain=maximum,edge=edges,views=int(mask.any(axis=(1,2)).sum())))
    return rows


def gate(dev,classes):
    sizes=[len(dev[c]['P']) for c in classes]
    require(len(classes)==10 and sum(sizes)==59,'normal development cohort')
    w=ps.bootstrap_views(sizes,seed=420122,draws=10000)
    out={}
    for metric in ('area','objects'):
        dy=[]
        for c,xw in zip(classes,w,strict=True):
            dif=np.array([(u[metric]-v[metric])/(u['pixels'] if metric=='area' else 1)
                          for u,v in zip(dev[c]['C20'],dev[c]['P'],strict=True)])
            dy.append(100*(xw@dif)/len(dif))
        vec=np.mean(dy,axis=0);out[metric]=[float(vec[0]),*np.quantile(vec[1:],[.025,.975],method='linear').tolist()]
    dom={m:sum(r['domains'] for c in classes for r in dev[c][m]) for m in ['C20','P']}
    out.update(domains=dom,verdict=ps.development(dom['C20'],dom['P'],out['area'][2],out['objects'][2]))
    return out
