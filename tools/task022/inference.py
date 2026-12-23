"""Frozen B/14 reg4 Block-8 only; all model/data dependencies must already be local.
Normal train/cal/dev and prediction share these functions; there is no label API.
"""
import io, sys, time
from pathlib import Path
import numpy as np
from PIL import Image
from .design import ALL,LAMPS,PHASES,align,make,numeric,paircost,render,require,w_effect
from .io import ROOT,git,rgb,sha,read,verified_bytes

def network(upstream,weights):
    from tools.comprehensive.offline import enable_offline
    enable_offline()
    import torch
    from vicad_syn.models.backbone import FrozenBackbone
    cfg=read(ROOT/"vicad_syn/configs/experiment.json")
    require(git("rev-parse","HEAD",cwd=upstream)==cfg["upstream_revision"] and
            not git("status","--porcelain","--untracked-files=all",cwd=upstream),"upstream not verified clean")
    require(sha(weights)==cfg["backbone_sha256"] and Path(weights).name==cfg["backbone"],"weights mismatch")
    require(torch.cuda.is_available(),"CUDA unavailable")
    torch.manual_seed(420221)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=True
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.set_num_threads(4)
    sys.path.insert(0,str(Path(upstream).resolve()))
    net=FrozenBackbone(weights,cfg).encoder.cuda().eval()
    require(len(net.blocks)==12 and net.num_register_tokens==4 and not net.interpolate_antialias
            and net.interpolate_offset==.1 and not any(p.requires_grad for p in net.parameters()),"unexpected encoder")
    return net
def load_imgs(root,c,role,sid,digests):
    import hashlib,torch
    from torchvision.transforms import functional as TF
    paths=rgb(root,c,role,sid)
    out=[]; sizes=[]
    for p,h in zip(paths,digests,strict=True):
        data=verified_bytes(p,h)
        with Image.open(io.BytesIO(data)) as im:
            require(im.format=="PNG" and im.mode=="RGB","expected 24-bit RGB PNG")
            sizes.append(im.size)
            out.append(TF.to_tensor(im.resize((448,448),Image.Resampling.BILINEAR)))
    require(len(set(sizes))==1 and min(sizes[0])>=224,"inconsistent source/image dimensions")
    return torch.stack(out),list(sizes[0])
def features(net,images,p,lights=LAMPS):
    import torch
    from torch.nn import functional as F
    from torchvision.transforms import functional as TF
    from tools.attribution.miispr_math import shift
    require(p in PHASES and sorted(set(lights))==list(lights) and set(lights)<=set(LAMPS),"encoder selection")
    z=images[[j-1 for j in lights]]; t=PHASES.index(p);dx,dy=((0,0),(1,0),(0,1),(1,1))[t]
    with torch.inference_mode():
        z=TF.normalize(shift(z,t).cuda(),[.485,.456,.406],[.229,.224,.225])
        h=net.prepare_tokens_with_masks(z)
        for block in net.blocks[:8]: h=block(h)
        require(tuple(h.shape)==(len(z),1029,768),"wrong CLS/reg/patch layout")
        h=F.normalize(net.norm(h)[:,5:].float(),dim=-1).half()
        require(bool(torch.isfinite(h).all()) and (h.float().norm(dim=-1)-1).abs().max()<=.005,"invalid feature")
        return h.reshape(len(z),32,32,768)[:,:32-dy,:32-dx].contiguous().cpu().numpy()
def unit(a):
    import torch
    return torch.nn.functional.normalize(torch.as_tensor(a,device="cuda").float(),dim=-1)
def gamma(b):
    import torch
    x=b.flatten(2,3).permute(1,2,0,3)
    v=(2-2*(x@x.transpose(-1,-2))).clamp_min_(0)
    off=v[...,~torch.eye(len(b),dtype=torch.bool,device=b.device)]
    return .05*max(float(np.median(off.cpu().numpy())),1e-6)
def match(q,b,pen,loo):
    """Same-light same-phase, legal 5 x 5; no padding in matching. Fit excludes own row."""
    import torch
    require(q.shape[1:]==b.shape[1:] and torch.isfinite(q).all() and len(b)==18,"bank geometry")
    n,l,h,w,_=q.shape
    require(not loo or n==18,"LOO identity axis")
    parts=[]
    for start in range(0,l,2):
        a=q[:,start:start+2].permute(1,2,3,0,4)
        ref=b[:,start:start+2].permute(1,2,3,0,4)
        best=a.new_full(a.shape[:-1],torch.inf)
        for dy in range(-2,3):
            for dx in range(-2,3):
                y=slice(max(0,-dy),min(h,h-dy));x=slice(max(0,-dx),min(w,w-dx))
                v=2-2*(a[:,y,x]@ref[:,y.start+dy:y.stop+dy,x.start+dx:x.stop+dx].transpose(-1,-2))
                if loo: v.diagonal(dim1=-1,dim2=-2).fill_(torch.inf)
                best[:,y,x]=torch.minimum(best[:,y,x],v.amin(-1).clamp_min_(0)+pen*(dx*dx+dy*dy)/4)
        parts.append(best)
    lights=torch.cat(parts,dim=0)
    require(torch.isfinite(lights).all(),"nonfinite matching distance")
    return lights.permute(3,0,1,2).cpu().numpy(),lights.mean(0).permute(2,0,1).cpu().numpy()
def build(net,root,c,rows,out):
    """Build 18 references per light/phase and compute 18 x leave-one-reference-out maps."""
    from .io import write
    out.mkdir(parents=True,exist_ok=False)
    require(len(rows)==18,"reference count")
    source=[load_imgs(root,c,"train",sid,hs)[0] for sid,hs in rows]
    banks={}; scales={}; maps={}; artifacts={}
    for p in PHASES:
        b=np.stack([features(net,im,p) for im in source])
        path=out/(p+".npy")
        with path.open("xb") as f: np.save(f,b,allow_pickle=False)
        banks[p]=b;artifacts[path.name]=sha(path)
        v=unit(b); scales[p]=gamma(v)
        maps[p],_=match(v,v,scales[p],True)
    arr=np.stack([np.stack([np.stack([align(maps[p][i,l-1],p) for p in PHASES]) for l in LAMPS])
                  for i in range(18)])
    design=make(c,paircost(w_effect(arr)))
    return banks,scales,design,artifacts
def native(net,imgs,banks,scales,keys=ALL):
    """Explicit selection sent to encoder and matching (no lookup of non-selected phases/lights).
    The main sensitivity run calls this ONCE with all 24, not separately for each direction.
    """
    import torch
    require(tuple(keys)==tuple(k for k in ALL if k in keys),"invalid selected order")
    raw={}; avg=None
    for p in PHASES:
        ls=tuple(i for i in LAMPS if (i,p) in keys)
        if not ls: continue
        feats=unit(features(net,imgs,p,ls)[None])
        v=unit(banks[p][:,[i-1 for i in ls]])
        # Frozen two-row deployment shape; identical duplicate is not an extra image encoding.
        z,mean=match(feats.repeat(2,1,1,1,1),v,scales[p],False)
        require(np.array_equal(z[0],z[1]),"duplicated query layout inconsistent")
        for j,i in enumerate(ls): raw[i,p]=numeric((i,p),z[0,j])
        if p=="O" and ls==LAMPS: avg=mean[0]
    return {k:raw[k] for k in keys},avg
def diagnostics(raw,avg,maps,design):
    from .design import f24,allocations,selected,readout
    a=np.stack([[align(raw[i,p],p) for p in PHASES] for i in LAMPS])[None]
    e=paircost(w_effect(a)); f=f24(raw)
    pp=tuple(map(tuple,design["pairs"]))
    # FP64 F24 is the exact-arithmetic node comparator; B24 is the historical actual pixel reference.
    nodes={}
    for m,kk in allocations(design).items():
        if m not in ("B12","B24","C12","R12"):continue
        g=readout(selected(raw,kk),kk,m,avg if m in ("B12","B24") else None)
        nodes[m]=float(np.mean((g.astype(float)-f)**2))
    return dict(node_mse_to_f64_F24=nodes,expected_C=sum(e[p] for p in pp)/36,expected_R=sum(e.values())/180,
                f24_node_min=float(f.min()),f24_node_max=float(f.max()),
                pixel_mse={m:float(np.mean((x.astype(float)-maps["B24"])**2)) for m,x in maps.items()})
