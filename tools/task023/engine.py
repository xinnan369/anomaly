"""Offline ViT-S/14-reg4 physical kernels; no stage orchestration or imports of old runners.

PyTorch/CUDA loaded lazily so provenance, design mathematics and resource arithmetic can
also run on a CPU-only machine with NumPy. Stored features are explicitly half precision.
"""
import io
import subprocess
from pathlib import Path
import numpy as np
from PIL import Image
from .common import CFG, PHASES, require, sha
from .phase import Native
from tools.attribution import phase_math as pm


def spec(phase):
    dy,dx=pm.SHIFTS[phase]
    return (32-dy,32-dx)


def model(local_code,weight):
    import torch
    local_code=Path(local_code);weight=Path(weight)
    require(torch.cuda.is_available(),'BLOCKED_NO_CUDA')
    require(weight.is_file() and not weight.is_symlink() and weight.name==CFG['weight'] and
            weight.stat().st_size==CFG['weight_bytes'] and sha(weight)==CFG['weight_sha256'],'BLOCKED_WEIGHT_IDENTITY')
    # Never resolve an online hub id. Untracked code may shadow imports; refuse it, too.
    def g(*a):
        return subprocess.check_output(['git',*a],cwd=local_code,text=True).strip()
    require(g('rev-parse','HEAD')==CFG['model_code'] and not g('status','--porcelain','--untracked-files=all'),
            'BLOCKED_MODEL_SOURCE')
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    net=torch.hub.load(str(local_code),'dinov2_vits14_reg',source='local',pretrained=False)
    state=torch.load(str(weight),map_location='cpu',weights_only=True)
    net.load_state_dict(state,strict=True)
    require(net.embed_dim==384 and net.num_register_tokens==4 and len(net.blocks)==12 and
            tuple(net.patch_embed.patch_size)==(14,14),'wrong small-register architecture')
    return net.eval().requires_grad_(False).float().cuda()


def frame(raw):
    with Image.open(io.BytesIO(raw)) as im:
        require(im.format=='PNG' and im.size==(1024,1024),'not release RGB size/codec')
        a=np.array(im.convert('RGB').resize((448,448),Image.Resampling.BILINEAR))
    return np.ascontiguousarray(a.transpose(2,0,1))


def patch_tokens(net,images,phase,device='cuda'):
    import torch
    from torch.nn import functional as F
    dy,dx=pm.SHIFTS[phase];h,w=spec(phase)
    require(images.ndim==4 and images.shape[1:]==(3,448,448) and images.dtype==np.uint8,'RGB tensor')
    with torch.inference_mode():
        x=torch.from_numpy(images).to(device=device,dtype=torch.float32)/255
        if dx or dy:
            x=F.pad(x,(0,7*dx,0,7*dy),mode='reflect')[...,7*dy:,7*dx:]
        mean=x.new_tensor([.485,.456,.406])[None,:,None,None]
        std=x.new_tensor([.229,.224,.225])[None,:,None,None]
        t=net.prepare_tokens_with_masks((x-mean)/std)
        for k in range(8):
            t=net.blocks[k](t)
        require(t.shape==(len(x),1029,384) and net.num_register_tokens==4,'actual token layout')
        v=F.normalize(net.norm(t)[:,5:].float(),dim=-1).half()
        require(bool(v.isfinite().all()) and float((v.float().norm(dim=-1)-1).abs().max())<=.005,
                'patch-token norm')
        return v.view(len(x),32,32,384)[:,:h,:w].cpu().contiguous().numpy()


def encode(net,frames,phase):
    # strict same two-row operational batching (10 lamps per row); fit uses chunks of 20 RGBs
    z=np.asarray(frames)
    require(z.ndim==5 and z.shape[1:]==(10,3,448,448),'RGB object/lamp layout')
    flat=z.reshape(-1,3,448,448)
    out=np.concatenate([patch_tokens(net,flat[k:k+20],phase) for k in range(0,len(flat),20)])
    return out.reshape(len(z),10,*spec(phase),384)


def gamma(bank,device='cuda'):
    import torch
    from torch.nn import functional as F
    require(bank.ndim==5 and bank.shape[:2]==(18,10) and bank.dtype==np.float16,'gamma normal bank')
    vals=[]
    with torch.inference_mode():
        for l in range(10):
            b=F.normalize(torch.from_numpy(np.ascontiguousarray(bank[:,l])).to(device).float(),dim=-1)
            y=b.permute(1,2,0,3)
            d=(2-2*(y@y.transpose(-1,-2))).clamp_min_(0)
            mask=~torch.eye(18,dtype=torch.bool,device=device)
            vals.append(d[...,mask].cpu().numpy().ravel())
    v=float(np.median(np.concatenate(vals)))
    require(np.isfinite(v),'gamma')
    return .05*max(v,1e-6)


def validate_match(q,bank,pen,qids,refs,fit):
    qids=tuple(qids);refs=tuple(refs)
    require(q.dtype==bank.dtype==np.float16 and q.ndim==5 and q.shape[1:]==bank.shape[1:] and
            q.shape[1]==10 and len(refs)==len(bank)==18 and len(qids)==len(q) and
            len(set(refs))==18 and len(set(qids))==len(q) and np.isfinite(pen) and pen>0,'matching schema')
    if fit == 'probe-loo':
        require(qids==refs[:2] and np.array_equal(q,bank[:2]),'held-out normal resource probe')
    elif fit is True:
        require(qids==refs and np.array_equal(q,bank),'LOO identities and features')
    else:
        require(fit is False and set(qids).isdisjoint(refs),'self match or role leakage')


def distances(q,bank,pen,qids,refs,*,fit=False,device='cuda'):
    """Same lamp/phase legal 5x5 with squared offset penalty. Identity-driven LOO only."""
    validate_match(q,bank,pen,qids,refs,fit)
    import torch
    from torch.nn import functional as F
    n,lights,H,W,_=q.shape
    out=[]
    with torch.inference_mode():
        for start in range(0,lights,2):
            def unit(x):
                a=torch.from_numpy(np.ascontiguousarray(x[:,start:start+2])).to(device)
                return F.normalize(a.float(),dim=-1).permute(1,2,3,0,4)
            l=unit(q);r=unit(bank);best=l.new_full(l.shape[:-1],torch.inf)
            for dy in range(-2,3):
                for dx in range(-2,3):
                    y=slice(max(0,-dy),min(H,H-dy));x=slice(max(0,-dx),min(W,W-dx))
                    ref=r[:,y.start+dy:y.stop+dy,x.start+dx:x.stop+dx]
                    vv=2-2*(l[:,y,x]@ref.transpose(-1,-2))
                    if fit == 'probe-loo':
                        for k in range(len(qids)): vv[...,k,k]=torch.inf
                    elif fit: vv.diagonal(dim1=-1,dim2=-2).fill_(torch.inf)
                    z=vv.amin(-1).clamp_min_(0)+pen*(dx*dx+dy*dy)/4
                    best[:,y,x]=torch.minimum(best[:,y,x],z)
            out.append(best)
        fields=torch.cat(out)
        require(bool(torch.isfinite(fields).all()),'nonfinite distances')
        return (fields.permute(3,0,1,2).cpu().numpy(),
                fields.mean(0).permute(2,0,1).cpu().numpy())


def pack(native,i,c,j):
    return {(l,p):Native(c,j,l,p,native[p][0][i,l-1]) for l in range(1,11) for p in PHASES}


def readout(z):
    # Use the exact same base-kernel + linear subdivision residual as 013/019.
    from tools.attribution.miispr_math import pixels
    return pixels(np.asarray(z,dtype=np.float32).reshape(1,-1))[0]


def footprint():
    cells=sum(h*w for h,w in map(spec,PHASES))
    bank=18*10*cells*384*2*10*12
    preds=699*12*224*224*4*6
    # Extra normal/cal/dev scratch, temp memmaps, audit buffers are not in lower bound.
    return dict(patches_per_lamp_four_phases=cells,bank_bytes=bank,seen_maps_bytes=preds,
                physical_images={r:n*12*40 for r,n in CFG['roles'].items()},
                distinct_rgb={r:n*12*10 for r,n in CFG['roles'].items()},
                per_view_deployment=dict(CFG['methods']),speed_claim=False)
