"""Pure frozen six-light design; native maps in lamp-major O,H,V,D order."""
from itertools import combinations, product
import numpy as np
from tools.attribution.phase_math import align, matchings, PHASES

CLASSES=("CandyCane","ChocolateCookie","ChocolatePraline","Confetto","GummyBear",
         "HazelnutTruffle","LicoriceSandwich","Lollipop","Marshmallow","PeppermintCandy")
LAMPS=tuple(range(1,7))
EDGES=tuple(combinations(LAMPS,2))
ALL=tuple((i,p) for i in LAMPS for p in PHASES)
METHODS=("A6","B12","P12","R12","C12","B24")
BUDGET=dict(zip(METHODS,(6,12,12,12,12,24)))
def require(ok, msg):
    if not ok: raise ValueError(msg)
def rng(seed, cls, stream=0):
    # Equivalent to SeedSequence(seed).spawn(10)[i].spawn(...)[j]; random access.
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(
        seed,spawn_key=(CLASSES.index(cls),stream))))
def intervals(x):
    require(np.isfinite(x).all(),"undefined draws")
    return [float(v) for v in np.quantile(x,[.025,.975,.0125,.9875],method="linear")]
def split(cls, train, val):
    def permute(values, n, k):
        a=sorted(values)
        require(len(a)==len(set(a))==n,"incomplete/duplicate split identities")
        return [a[i] for i in rng(420220,cls,k).permutation(n)]
    t=permute(train,1000,0); v=permute(val,100,1)
    return dict(reference=t[:18],calibration=v[:50],development=v[50:])
def cut(pos):
    require(len(pos)==len(set(pos))==3 and set(pos)<=set(LAMPS),"unbalanced sign")
    return tuple((i,p) for i,p in ALL if p in (("O","D") if i in pos else ("H","V")))
def balanced():
    return tuple(combinations(LAMPS,3))
def paired(pairs):
    return tuple(tuple(sorted(z)) for z in product(*pairs))
def w_effect(a):
    a=np.asarray(a,dtype=np.float64)
    require(a.ndim>=3 and a.shape[1:3]==(6,4) and a.size and np.isfinite(a).all(),"N x six lamps x OHVD required")
    o,h,v,d=np.moveaxis(a,2,0)
    return (o-h-v+d)/4.
def paircost(w):
    return {e: float(np.mean((w[:,e[0]-1]-w[:,e[1]-1])**2)) for e in EDGES}
def q(cost, pos):
    signs={i:1 if i in pos else -1 for i in LAMPS}
    require(pos in balanced() and set(cost)==set(EDGES),"invalid contrast")
    return -sum(signs[i]*signs[j]*cost[i,j] for i,j in EDGES)/36
def make(cls, cost):
    require(set(cost)==set(EDGES) and all(np.isfinite(x) and x>=0 for x in cost.values()),"invalid design distances")
    ranked=sorted((sum(cost[e] for e in pp),pp) for pp in matchings(LAMPS))
    best,pairs=ranked[0]
    b=tuple(int(x) for x in rng(420221,cls,0).permutation(LAMPS))
    r=tuple(sorted(int(i) for i in rng(420221,cls,1).permutation(LAMPS)[:3]))
    c=tuple(sorted(e[j] for e,j in zip(pairs,rng(420221,cls,2).integers(0,2,3))))
    return dict(category=cls,pairs=pairs,B=b,R=r,C=c,distances=[cost[e] for e in EDGES],
                ties=sum(x[0]==best for x in ranked),expected_C=best/36,
                expected_R=sum(cost.values())/180,edge_order=EDGES)
def allocations(des):
    b=des["B"]; pairs=tuple(map(tuple,des["pairs"]))
    require(sorted(b)==list(LAMPS) and pairs in matchings(LAMPS),"invalid fit design")
    bg={lamp:("H","V","D")[j//2] for j,lamp in enumerate(b)}
    out={"A6":tuple(z for z in ALL if z[1]=="O"),"B12":tuple((i,p) for i,p in ALL if p in ("O",bg[i])),
         "R12":cut(des["R"]),"C12":cut(des["C"]),"B24":ALL}
    for prefix,family in (("pair",paired(pairs)),("random",balanced())):
        for i,pos in enumerate(family): out[f"{prefix}{i:02}"]=cut(pos)
    return out
def numeric(k,z):
    i,p=k
    dy,dx={"O":(0,0),"H":(0,1),"V":(1,0),"D":(1,1)}[p]
    require(i in LAMPS and z.dtype==np.float32 and z.shape==(32-dy,32-dx) and np.isfinite(z).all(),
            "invalid native slice")
    return z
def selected(raw, keys):
    # Explicit bounded interface; never iterates or requests values outside keys.
    return {k:numeric(k,np.asarray(raw[k])) for k in keys}
def readout(cells, keys, mode, native_avg=None):
    keys=tuple(keys)
    require(tuple(cells)==keys and keys==tuple(k for k in ALL if k in keys),"wrong key set/order")
    require(len(keys)==(BUDGET.get(mode,12)) and len(set(keys))==len(keys),"query budget")
    if mode=="A6":
        require(keys==tuple(k for k in ALL if k[1]=="O"),"A6 not all O")
        require(native_avg is not None,"native torch 6-light FP32 average required")
        return numeric((1,"O"),native_avg)
    if mode in ("B12","B24"):
        from . import geometry as mm
        require(native_avg is not None,"missing historical FP32 six-light average")
        require(all((i,"O") in cells for i in LAMPS),"missing O")
        scale=len(keys); z=mm.lift(numeric((1,"O"),native_avg)).astype(float)*(6/scale)
        for t,p in enumerate(PHASES[1:],1):
            ids=[j for j in LAMPS if (j,p) in cells]
            require(len(ids)==(2 if mode=="B12" else 6),"incorrect phase multiplicity")
            dx,dy=mm.PHASES[t]
            z+=mm.interpolate(np.stack([cells[j,p] for j in ids]).astype(float).sum(0),
                              (np.arange(63)-dx)/2,(np.arange(63)-dy)/2)/scale
        return z.astype(np.float32)
    pos=tuple(i for i in LAMPS if (i,"O") in cells)
    require(keys==cut(pos),"not OD/HV allocation")
    return (sum(align(numeric(k,cells[k]),k[1]) for k in keys)/12).astype(np.float32)
def f24(cells):
    require(tuple(cells)==ALL,"F24 requires 24 in lamp-major order")
    return sum(align(numeric(k,cells[k]),k[1]) for k in ALL)/24
def render(raw, avg, design, directions=True):
    from tools.attribution.miispr_math import pixels
    from .geometry import transfer
    result={}
    for m,key in allocations(design).items():
        if not directions and m not in METHODS: continue
        z=readout(selected(raw,key),key,m,avg if m in ("A6","B12","B24") else None)
        result[m]=pixels(z.ravel()[None])[0]
    result["P12"]=transfer(result["A6"],result["B12"])
    return result
