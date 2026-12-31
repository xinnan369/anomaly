"""CSEM-MISD TASK-025C frozen numerical kernels.

Inherited geometry, token encoder, alignment and readout from TASK-023 (#73);
only the number/identity of normal objects and lamps and pre-registered sampling
change. No asset, mask, label, or network I/O in these kernels.
"""
from dataclasses import dataclass
from itertools import combinations
from functools import lru_cache
import numpy as np
from tools.attribution import phase_math as pm

# Exact #73 weight/source identities, no alternative backbone or download fallback.
MODEL_CODE = '7764ea0f912e53c92e82eb78a2a1631e92725fc8'
WEIGHT_SHA256 = 'f433177089a681826f849f194ece3bb48f4d63fb38d32fc837e3dc7a4e5641fb'
WEIGHT_BYTES = 88291785
WEIGHT_NAME = 'dinov2_vits14_reg4_pretrain.pth'


PHASES = ("O", "H", "V", "D")
METHODS = ("A", "B", "R", "C", "Full", "P")
FIRST = {4:(1,4,7,10), 6:(1,3,5,7,9,11), 8:(1,2,4,5,7,8,10,11), 12:tuple(range(1,13))}
ALLOC = {4:(2,1,1), 6:(2,2,2), 8:(3,3,2), 12:(4,4,4)}


def require(condition, message):
    if not condition:
        raise ValueError(message)



def spec(phase):
    dy,dx=pm.SHIFTS[phase]
    return 32-dy,32-dx


def model(local_code,weight):
    """Exact same offline backbone checkpoint/source test and frozen block-8 setup."""
    import hashlib
    import subprocess
    from pathlib import Path
    import torch
    local_code=Path(local_code);weight=Path(weight)
    require(torch.cuda.is_available(),"BLOCKED_NO_CUDA")
    require(weight.is_file() and not weight.is_symlink() and weight.name==WEIGHT_NAME and
            weight.stat().st_size==WEIGHT_BYTES,"BLOCKED_WEIGHT_IDENTITY")
    hasher=hashlib.sha256()
    with weight.open("rb") as f:
        for chunk in iter(lambda:f.read(1<<20),b""):hasher.update(chunk)
    require(hasher.hexdigest()==WEIGHT_SHA256,"BLOCKED_WEIGHT_HASH")
    def git(*a):
        return subprocess.check_output(["git",*a],cwd=local_code,text=True).strip()
    require(git("rev-parse","HEAD")==MODEL_CODE and
            not git("status","--porcelain","--untracked-files=all"),"BLOCKED_MODEL_SOURCE")
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    net=torch.hub.load(str(local_code),"dinov2_vits14_reg",source="local",pretrained=False)
    state=torch.load(str(weight),map_location="cpu",weights_only=True)
    net.load_state_dict(state,strict=True)
    require(net.embed_dim==384 and net.num_register_tokens==4 and len(net.blocks)==12 and
            tuple(net.patch_embed.patch_size)==(14,14),"wrong register ViT-S architecture")
    return net.eval().requires_grad_(False).float().cuda()


def patch_tokens(net,images,phase,device="cuda"):
    """Original #73 physical token kernel; images are preprocessed uint8 grayscale x3."""
    import torch
    from torch.nn import functional as F
    dy,dx=pm.SHIFTS[phase];h,w=spec(phase)
    require(images.ndim==4 and images.shape[1:]==(3,448,448) and images.dtype==np.uint8,"RGB tensor")
    require(np.array_equal(images[:,0],images[:,1]) and np.array_equal(images[:,1],images[:,2]),
            "expected identical grayscale RGB copies")
    with torch.inference_mode():
        x=torch.from_numpy(images).to(device=device,dtype=torch.float32)/255
        if dx or dy:
            x=F.pad(x,(0,7*dx,0,7*dy),mode="reflect")[...,7*dy:,7*dx:]
        mean=x.new_tensor([.485,.456,.406])[None,:,None,None]
        std=x.new_tensor([.229,.224,.225])[None,:,None,None]
        t=net.prepare_tokens_with_masks((x-mean)/std)
        for k in range(8):
            t=net.blocks[k](t)
        require(t.shape==(len(x),1029,384) and net.num_register_tokens==4,"token layout")
        v=F.normalize(net.norm(t)[:,5:].float(),dim=-1).half()
        require(bool(v.isfinite().all()) and float((v.float().norm(dim=-1)-1).abs().max())<=.005,
                "patch-token norm")
        return v.view(len(x),32,32,384)[:,:h,:w].cpu().contiguous().numpy()


def encode(net,frames,phase,batch_size=4,device="cuda"):
    """Protocol-identical tokens, explicit batch-size change for 16GiB device."""
    z=np.asarray(frames)
    require(z.ndim==5 and z.shape[2:]==(3,448,448) and batch_size>=1,"RGB object/lamp layout")
    flat=z.reshape(-1,3,448,448)
    y=np.concatenate([patch_tokens(net,flat[k:k+batch_size],phase,device)
                      for k in range(0,len(flat),batch_size)])
    return y.reshape(len(z),z.shape[1],*spec(phase),384)


# Exact numerical kernels ported from tools/attribution/miispr_math.py lift,
# interpolate and pixels, to avoid parsing unrelated Python 3.11-only syntax
# in that historical module on the Windows 3.10 Blackwell environment.
def lift(a):
    b = np.empty((*a.shape[:-2], 63, 63), dtype=a.dtype)
    b[..., ::2, ::2] = a
    b[..., ::2, 1::2] = (a[..., 1:] + a[..., :-1]) * 0.5
    b[..., 1::2, :] = (b[..., :-1:2, :] + b[..., 2::2, :]) * 0.5
    return b


def interpolate(a, x, y):
    def blend(b, u, axis):
        u = u.clip(0, b.shape[axis] - 1)
        i = np.floor(u).astype(int)
        t = (u - i).astype(b.dtype)
        if axis == -2:
            t = t[:, None]
        return (
            b.take(i, axis) * (1 - t)
            + b.take(np.minimum(i + 1, b.shape[axis] - 1), axis) * t
        )
    return blend(blend(a, x, -1), y, -2)


def pixels(a):
    import torch
    from torch.nn import functional as F
    side = round(a.shape[-1] ** 0.5)
    v = torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)).reshape(
        -1, 1, side, side
    )
    if side != 63:
        return (
            F.interpolate(v, size=224, mode="bilinear", align_corners=False)
            .numpy()
            .reshape(*a.shape[:-1], 224, 224)
        )
    u = (np.arange(224) + 0.5 - 3.5) / 3.5
    pieces = []
    for t in v[:, 0].split(24):
        b = t[:, ::2, ::2].contiguous()
        anchor = F.interpolate(
            b[:, None], size=224, mode="bilinear", align_corners=False
        )[:, 0].numpy()
        pieces.append(anchor + interpolate(t.numpy() - lift(b.numpy()), u, u))
    return np.concatenate(pieces).reshape(*a.shape[:-1], 224, 224)


def readout(z):
    return pixels(np.asarray(z,dtype=np.float32).reshape(1,-1))[0]


def lamp_groups(L):
    require(L in FIRST, "unsupported lamp budget")
    out = []
    for k in range(12):
        row = tuple(sorted(501+(i-1+k)%12 for i in FIRST[L]))
        if row not in out:
            out.append(row)
    return out


def rng(class_index, view, L, group_index, stream):
    require(class_index in (0,1) and view==0 and L in FIRST and
            0 <= group_index < len(lamp_groups(L)) and stream in (0,1,2),
            "invalid fixed design substream")
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(
        [420252, class_index, view, L, group_index, stream])))


def _sort(keys):
    return tuple(sorted(keys,key=lambda k:(k[0], PHASES.index(k[1]))))


def _cut(lamps, positives):
    return _sort((i,p) for i in lamps for p in (("O","D") if i in positives else ("H","V")))


@lru_cache(maxsize=None)
def matchings(lamps):
    return pm.matchings(lamps)


def fit_design(aligned_fit, lamps, class_index, view=0, group_index=0):
    lamps=tuple(lamps);L=len(lamps)
    require(lamps==lamp_groups(L)[group_index], "noncanonical lamp group")
    a=np.asarray(aligned_fit,dtype=np.float64)
    require(a.shape==(10,L,4,63,63) and np.isfinite(a).all(),
            "need precisely ten aligned normal LOO objects")
    w=(a[:,:,0]-a[:,:,1]-a[:,:,2]+a[:,:,3])/4
    edges=list(combinations(lamps,2));indices={l:i for i,l in enumerate(lamps)}
    costs={e:float(np.mean((w[:,indices[e[0]]]-w[:,indices[e[1]]])**2)) for e in edges}
    # Explicit Python FP64 scalar sum in canonical edge order; rank lexically on exact ties.
    ranked=sorted((sum(costs[e] for e in pairs),pairs) for pairs in matchings(lamps))
    value,pairs=ranked[0]
    eq=sum(x==value for x,_ in ranked)
    c_sign=rng(class_index,view,L,group_index,2).integers(0,2,size=L//2)
    c_pos={pair[int(s)] for pair,s in zip(pairs,c_sign)}
    r_pos=set(map(int,rng(class_index,view,L,group_index,1).permutation(lamps)[:L//2]))
    order=rng(class_index,view,L,group_index,0).permutation(lamps)
    split=np.cumsum(ALLOC[L])[:-1]
    b_groups={p:tuple(sorted(map(int,k))) for p,k in zip(PHASES[1:],np.split(order,split))}
    selected={"A":_sort((l,"O") for l in lamps),
              "B":_sort([(l,"O") for l in lamps]+[(l,p) for p,g in b_groups.items() for l in g]),
              "R":_cut(lamps,r_pos), "C":_cut(lamps,c_pos),
              "Full":_sort((l,p) for l in lamps for p in PHASES)}
    e_c=value/L**2;e_r=sum(costs.values())/(L**2*(L-1))
    return dict(lamps=lamps, class_index=class_index,view=view,L=L,group_index=group_index,
                selected=selected,B_groups=b_groups,pairs=pairs,
                c_positive=sorted(c_pos),r_positive=sorted(r_pos),ties=eq,
                matching_count=len(ranked),costs=[[i,j,costs[i,j]] for i,j in edges],
                Q_C=e_c,Q_R=e_r,Q_ratio=e_c/e_r if e_r else None)


@dataclass(frozen=True)
class Native:
    class_index:int
    view:int
    lamp:int
    phase:str
    grid:np.ndarray


def _grid(source,key,design):
    x=source[key]
    if isinstance(x,Native):
        require((x.class_index,x.view,x.lamp,x.phase)==(design["class_index"],design["view"],*key),
                "misbound class/view/lamp/phase")
        x=x.grid
    a=np.asarray(x)
    require(a.shape==spec(key[1]) and a.dtype==np.float32 and np.isfinite(a).all(),
            "invalid native score grid")
    return a


def align_fit(native_maps,lamps):
    """native_maps[(lamp,phase)] is N,H,W, same fit identity order for all keys."""
    a=np.stack([np.stack([np.stack([pm.align(z,phase) for z in native_maps[lamp,phase]])
                   for phase in PHASES],axis=1) for lamp in lamps],axis=1)
    require(a.shape==(10,len(lamps),4,63,63), "fit array shape")
    return a


def _keys_for(design,method):
    lamps=tuple(design["lamps"]); L=len(lamps)
    require(lamps==lamp_groups(L)[design["group_index"]], "design lamp order changed")
    keys=tuple(map(tuple,design["selected"][method]))
    require(keys==_sort(keys) and len(set(keys))==len(keys), "repeated or unsorted keys")
    count={"A":1,"B":2,"R":2,"C":2,"Full":4}[method]
    require(len(keys)==count*L and all(l in lamps and p in PHASES for l,p in keys),
            "invalid selected keys")
    for l in lamps:
        ph=tuple(p for k,p in keys if k==l)
        require(len(ph)==count, "unequal lamp budget")
        if method=="A": require(ph==("O",),"A budget")
        elif method=="B": require("O" in ph,"B original phase")
        elif method in ("C","R"): require(ph in (("O","D"),("H","V")),"bad sign")
    if method in ("C","R"):
        positive={l for l,p in keys if p=="O"}
        require(len(positive)==L//2, "unbalanced complementary phases")
        if method=="C":
            pairs=list(map(tuple,design["pairs"]))
            require(sorted(i for p in pairs for i in p)==list(lamps) and
                    all(sum(i in positive for i in pair)==1 for pair in pairs),
                    "invalid matching orientation")
    if method=="B":
        require(tuple(sum(p==ph for _,p in keys) for ph in PHASES[1:])==ALLOC[L],"B allocation")
    return keys


def _native_selected(source,design,method):
    keys=_keys_for(design,method); L=design["L"]
    # This is the only source read path. Each selected key is opened once,
    # no iteration over source, and no access to unselected metadata or values.
    selected={k:_grid(source,k,design) for k in keys}
    if method in ("A","B","Full"):
        # The former device mean is here FP32 CPU mean over that exact lamp group.
        # Same FP32 reduction dtype, then historical phase-grouped FP64 sum.
        anchor=np.stack([selected[l,"O"] for l in design["lamps"]]).mean(axis=0,dtype=np.float32)
        if method=="A":return anchor
        z=lift(anchor).astype(np.float64)*(L/len(keys))
        for p in PHASES[1:]:
            arr=[selected[k] for k in keys if k[1]==p]
            z+=pm.align(np.stack(arr).astype(np.float64).sum(axis=0),p)/len(keys)
        return z.astype(np.float32)
    z=np.zeros((63,63),dtype=np.float64)
    for l,p in keys:
        z+=pm.align(selected[l,p],p)
    return (z/len(keys)).astype(np.float32)


def selected_map(source, design, method):
    """Return native A (32x32) or 63x63 map and frozen historical 224x224 readout."""
    require(method in METHODS[:-1], "invalid selected method")
    z=_native_selected(source,design,method)
    return z,readout(z)


def transfer(a,b):
    require(a.shape==b.shape and np.isfinite(a).all() and np.isfinite(b).all(),"P arrays")
    order=np.lexsort((a.ravel(),b.ravel()))
    p=np.empty(a.size,dtype=a.dtype)
    p[order]=np.sort(a,axis=None)
    return p.reshape(a.shape)


def predict_maps(native_source,design,*,include_diagnostics=True):
    # Full comparison path reads all 4L. Selected C/R remain independently callable.
    maps={};nodes={}
    for m in METHODS[:-1]:
        nodes[m],maps[m]=selected_map(native_source,design,m)
    maps["P"]=transfer(maps["A"],maps["B"])
    require(np.array_equal(np.sort(maps["P"],axis=None),np.sort(maps["A"],axis=None)),"P multiset")
    diag={}
    if include_diagnostics:
        a={(l,p):pm.align(_grid(native_source,(l,p),design),p)
           for l in design["lamps"] for p in PHASES}
        full=np.stack(list(a.values())).mean(axis=0)
        for m in ("B","R","C"):
            keys=_keys_for(design,m)
            score=sum(a[k] for k in keys)/len(keys)
            diag["node_"+m]=float(np.mean((score-full)**2))
            diag["pixel_"+m]=float(np.mean((maps[m].astype(float)-maps["Full"])**2))
        diag["full_node_max"]=float(np.max(np.abs(full-nodes["Full"])))
        diag["full_pixel_max"]=float(np.max(np.abs(readout(full.astype(np.float32))-maps["Full"])))
        require(diag["full_node_max"]<=2e-6 and diag["full_pixel_max"]<=1e-5,"group Full numeric regression")
    return maps,diag


def gamma_samples(bank,device="cuda",lamps=None):
    """Per-lamp same-grid different-normal distances, for exact group median.
    bank shape 10,L,H,W,384 FP16. Host arrays preserve all samples, not per-lamp medians.
    """
    import torch
    from torch.nn import functional as F
    require(bank.ndim==5 and bank.shape[0]==10 and bank.shape[-1]==384 and
            bank.dtype==np.float16,"normal bank shape/dtype")
    L=bank.shape[1];lamps=tuple(range(501,501+L)) if lamps is None else tuple(lamps)
    require(len(lamps)==L and len(set(lamps))==L,"gamma lamps")
    out={}
    with torch.inference_mode():
        mask=~torch.eye(10,dtype=torch.bool,device=device)
        for i,l in enumerate(lamps):
            b=F.normalize(torch.from_numpy(np.ascontiguousarray(bank[:,i])).to(device).float(),dim=-1)
            y=b.permute(1,2,0,3)
            d=(2-2*(y@y.transpose(-1,-2))).clamp_min_(0)
            out[l]=d[...,mask].cpu().numpy().ravel()
    return out


def group_gamma(samples,lamps):
    x=np.concatenate([samples[l] for l in lamps])
    require(np.isfinite(x).all() and x.size>0,"gamma finite samples")
    return .05*max(float(np.median(x)),1e-6)


def distances(q,bank,pen,qids,refs,*,fit=False,device="cuda"):
    """Same lamp, same phase, legal offsets and original TASK-023 penalty.
    Query/bank feature order supplied strictly by pre-validated source manifest.
    No candidate from the same fit identity can match itself.
    """
    import torch
    from torch.nn import functional as F
    qids=tuple(qids);refs=tuple(refs)
    require(q.dtype==bank.dtype==np.float16 and q.ndim==5 and q.shape[1:]==bank.shape[1:]
            and bank.shape[0]==len(refs)==10 and q.shape[0]==len(qids) and
            len(set(refs))==10 and len(set(qids))==len(qids) and q.shape[-1]==384 and
            np.isfinite(pen) and pen>0,"matching schema")
    if fit:
        require(qids==refs and np.array_equal(q,bank),"LOO exact identity and arrays")
    else:
        require(set(qids).isdisjoint(refs),"role leakage")
    n,L,H,W,_=q.shape
    out=[]
    with torch.inference_mode():
        for start in range(0,L,2):
            def unit(x):
                a=torch.from_numpy(np.ascontiguousarray(x[:,start:start+2])).to(device)
                return F.normalize(a.float(),dim=-1).permute(1,2,3,0,4)
            l=unit(q);r=unit(bank)
            best=l.new_full(l.shape[:-1],torch.inf)
            for dy in range(-2,3):
                for dx in range(-2,3):
                    y=slice(max(0,-dy),min(H,H-dy));x=slice(max(0,-dx),min(W,W-dx))
                    if y.start>=y.stop or x.start>=x.stop:continue
                    ref=r[:,y.start+dy:y.stop+dy,x.start+dx:x.stop+dx]
                    v=2-2*(l[:,y,x]@ref.transpose(-1,-2))
                    if fit:v.diagonal(dim1=-1,dim2=-2).fill_(torch.inf)
                    z=v.amin(-1).clamp_min_(0)+pen*(dx*dx+dy*dy)/4
                    best[:,y,x]=torch.minimum(best[:,y,x],z)
            out.append(best)
        fields=torch.cat(out)
        require(bool(torch.isfinite(fields).all()),"distance nonfinite")
        return fields.permute(3,0,1,2).contiguous().cpu().numpy()


def calibration_cuts(cal_maps):
    """Six independent normal items; each method's item pixel P99, then P95 higher."""
    cuts={}
    for m in METHODS[:-1]:
        a=np.asarray(cal_maps[m])
        require(a.shape==(6,224,224) and np.isfinite(a).all(),"six complete calibration maps")
        cut=float(np.quantile(np.quantile(a.reshape(6,-1),.99,axis=1,method="higher"),.95,method="higher"))
        require(np.isfinite(cut) and cut>0,"nonpositive calibration threshold")
        cuts[m]=cut
    cuts["P"]=cuts["A"]
    return cuts
