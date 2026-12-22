"""TASK-021 only: frozen online localization. Does not invoke historical entries."""
import hashlib
import io
import json
import sys
from pathlib import Path
from time import perf_counter_ns as clock

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F
from torchvision.transforms import functional as TF

from . import miispr_math as mm, fixed_area_math as fa, phase_math as pm

METHODS = ('A', 'B', 'P', 'C20', 'B40')
EXPECTED = dict(A=(10,0,0,0), B=(10,3,3,4), P=(10,3,3,4),
                C20=(5,5,5,5), B40=(10,10,10,10))
BATCH = 20
GRID_TOL = 2e-6
PIXEL_TOL = 1e-5


def require(ok, label):
    if not ok:
        raise ValueError(label)


def phase_groups(method, keys):
    keys = tuple(tuple(k) for k in keys)
    require(len(keys) == len(set(keys)) and all(0 <= l < 10 and 0 <= p < 4 for l,p in keys),
            'BLOCKED_BUDGET invalid key')
    out = tuple(tuple(l for l,p in keys if p == s) for s in range(4))
    require(tuple(map(len,out)) == EXPECTED[method], 'BLOCKED_BUDGET count')
    if method in ('B','P'):
        require(sorted(sum(out[1:], ())) == list(range(10)), 'BLOCKED_BUDGET B partition')
    if method == 'C20':
        require(all({p for l,p in keys if l == i} in ({0,3},{1,2}) for i in range(10)),
                'BLOCKED_BUDGET C20 pairing')
    return out


def read_rgb(root, records, counter=None):
    require(len(records) == 10, 'BLOCKED_BUDGET RGB')
    res = []
    for name, size, digest, w, h in records:
        path = (root / name).resolve()
        require(path.is_relative_to(root.resolve()), 'BLOCKED_ASSET path')
        b = path.read_bytes()
        if counter is not None:
            counter.append(1)
        require(len(b) == size and hashlib.sha256(b).hexdigest() == digest, 'BLOCKED_ASSET RGB digest')
        with Image.open(io.BytesIO(b)) as im:
            require(im.size == (w,h) == (1024,1024), 'BLOCKED_ASSET RGB dimensions')
            res.append(TF.to_tensor(im.convert('RGB').resize((448,448), Image.Resampling.BILINEAR)))
    return torch.stack(res)


def load_model(binding):
    from vicad_syn.models.backbone import FrozenBackbone
    upstream, weights, config = binding
    sys.path.insert(0, str(upstream))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.set_num_threads(4)
    net = FrozenBackbone(weights, config).cuda().encoder.eval()
    conv = net.patch_embed.proj
    require(conv.kernel_size == conv.stride == (14,14) and conv.padding == (0,0)
            and not net.interpolate_antialias and net.interpolate_offset == 0.1
            and not any(z.requires_grad for z in net.parameters()), 'BLOCKED_GEOMETRY backbone')
    return net


@torch.no_grad()
def encode(net, x, phase, trace):
    dx,dy = mm.PHASES[phase]
    chunks = []
    for raw in x.split(BATCH):
        t = TF.normalize(mm.shift(raw, phase).cuda(), [0.485,0.456,0.406],
                         [0.229,0.224,0.225])
        trace.append(tuple(t.shape))
        t = net.prepare_tokens_with_masks(t)
        for j in range(8):
            t = net.blocks[j](t)
        require(t.shape == (len(raw),1029,768) and net.num_register_tokens == 4, 'BLOCKED_GEOMETRY tokens')
        v = F.normalize(net.norm(t)[:,5:].float(), dim=-1).half()
        require(bool(v.isfinite().all()) and bool((v.float().norm(dim=-1)-1).abs().max() <= .005),
                'BLOCKED_NUMERIC embedding')
        chunks.append(v.reshape(-1,32,32,768)[:,:32-dy,:32-dx].contiguous())
    return torch.cat(chunks)


def unit(x):
    return F.normalize(x.float(), dim=-1)


def gamma(b):
    x = b.flatten(2,3).permute(1,2,0,3)
    a = (2-2*(x@x.transpose(-1,-2))).clamp_min_(0)
    off = ~torch.eye(len(b),dtype=torch.bool,device=b.device)
    return .05*max(float(np.median(a[...,off].cpu().numpy())),1e-6)


def match(q,b,pen,loo=False):
    n,lights,h,w,d = q.shape
    require(b.shape == (18,lights,h,w,d) and (not loo or n == 18), 'BLOCKED_SHAPE bank')
    parts=[]
    for start in range(0,lights,2):
        left=q[:,start:start+2].permute(1,2,3,0,4)
        right=b[:,start:start+2].permute(1,2,3,0,4)
        best=left.new_full(left.shape[:-1],torch.inf)
        for dy in range(-2,3):
            for dx in range(-2,3):
                y=slice(max(0,-dy),min(h,h-dy))
                x=slice(max(0,-dx),min(w,w-dx))
                v=2-2*(left[:,y,x]@right[:,y.start+dy:y.stop+dy,x.start+dx:x.stop+dx].transpose(-1,-2))
                if loo:
                    v.diagonal(dim1=-1,dim2=-2).fill_(torch.inf)
                best[:,y,x]=torch.minimum(best[:,y,x],v.amin(-1).clamp_min_(0)+pen*(dy*dy+dx*dx)/4)
        parts.append(best)
    lamps=torch.cat(parts)
    require(bool(lamps.isfinite().all()),'BLOCKED_NUMERIC match')
    return lamps.permute(3,0,1,2).cpu().numpy(),lamps.mean(0).permute(2,0,1).cpu().numpy()


def fuse(method, groups, maps, avg):
    if method == 'A':
        return avg[0][0]
    if method == 'C20':
        vals={(l+1,pm.PHASES[s]): maps[s][0,k] for s,ls in enumerate(groups)
              for k,l in enumerate(ls)}
        return pm.score(vals, tuple(vals))
    arrays=[maps[s] for s in (1,2,3)]
    subset=[np.arange(len(groups[s])) for s in (1,2,3)] if method in ('B','P') else None
    return fa.average(avg[0], arrays, subset)[0]


def pixels(g):
    return mm.pixels(np.ascontiguousarray(g).reshape(len(g),-1))


def elapsed(start):
    return (clock()-start)/1e9


class Timer:
    def __init__(self, diagnostic=False):
        self.diagnostic = diagnostic
        self.seconds = {}

    def call(self, stage, fn, *args, **kw):
        if not self.diagnostic:
            return fn(*args, **kw)
        torch.cuda.synchronize()
        t=clock()
        out=fn(*args, **kw)
        torch.cuda.synchronize()
        self.seconds[stage]=self.seconds.get(stage,0.0)+elapsed(t)
        return out


def run_item(net, rgb, rows, selections, gammas, bank_reader, method, diagnostic=False, audit=False):
    require(len(rows)==120 and len(selections)==len(gammas)==12, 'BLOCKED_BUDGET view')
    timer=Timer(diagnostic)
    trace, access, grids, anchors, distances, reads = [], [], [], [], [], []
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t=clock()
    for j in range(12):
        groups=phase_groups(method,selections[j][method])
        images=timer.call('rgb_read_decode_resize',read_rgb,rgb,rows[j*10:(j+1)*10],reads)
        maps,avgs={},{}
        for s,ls in enumerate(groups):
            if not ls:
                continue
            q=timer.call('preprocess_transfer_encode',encode,net,images[list(ls)],s,trace)
            bank,size=timer.call('bank_storage_transfer',bank_reader,j,s,ls)
            access.append((j,s,ls,size))
            maps[s],avgs[s]=timer.call('match',lambda:match(unit(q)[None],unit(bank),gammas[j][s]))
            del q, bank
        grids.append(timer.call('fusion',fuse,method,groups,maps,avgs))
        if method == 'P':
            anchors.append(avgs[0][0])
        if audit:
            distances.append(maps)
    g=np.stack(grids)
    out=timer.call('readout',pixels,g)
    a=None
    if method=='P':
        a=timer.call('readout',pixels,np.stack(anchors))
        out=timer.call('whole_object_sort',fa.transfer,a,out)
    torch.cuda.synchronize()
    seconds=elapsed(t)
    require(sum(z[0] for z in trace)==sum(EXPECTED[method])*12 and out.shape==(12,224,224)
            and bool(np.isfinite(out).all()),'BLOCKED_BUDGET or nonfinite output')
    return dict(seconds=seconds,reads=len(reads),grid=g,pixels=out,anchor=a,access=access,batches=trace,
                distances=distances,diagnostic=timer.seconds,
                allocated=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved())


def bank_path(directory,j,s):
    return directory / f'{j:02d}-{s}.npy'


def disk_reader(directory):
    def read(j,s,ls):
        p=bank_path(directory,j,s)
        dx,dy=mm.PHASES[s]
        arr=np.load(p,allow_pickle=False)
        require(arr.dtype==np.float16 and arr.shape==(18,len(ls),32-dy,32-dx,768), 'BLOCKED_SHAPE stored bank')
        return torch.from_numpy(arr).cuda(),p.stat().st_size
    return read


def fit_bank(net, root, rows, j, groups, trace):
    require(len(rows)==18,'BLOCKED_ROLE fit')
    x=torch.stack([read_rgb(root,z[10*j:10*(j+1)]) for z in rows])
    banks={}
    for s,ls in enumerate(groups):
        if ls:
            v=encode(net,x[:,list(ls)].flatten(0,1),s,trace)
            banks[s]=v.reshape(18,len(ls),*v.shape[1:]).cpu()
    return banks


def archive_compare(res,method,selected,historical):
    a_native,b_native,lamps=historical
    max_errors={'distances':0.0,'native_or_63':0.0,'pixel':0.0}
    grids=[]
    independent_b=[]
    for j in range(12):
        groups=phase_groups(method,selected[j][method])
        maps={s:lamps[j][s][None,list(ls)] for s,ls in enumerate(groups) if ls}
        for s, arr in maps.items():
            max_errors['distances']=max(max_errors['distances'],float(np.max(np.abs(res['distances'][j][s]-arr))))
        if method=='A':
            g=a_native[j]
        elif method in ('B','P'):
            g=b_native[j]
            independent_b.append(fuse(method,groups,maps,{0:a_native[j][None]}))
        elif method=='C20':
            g=fuse(method,groups,maps,{})
        else:
            g=fuse(method,groups,maps,{0:a_native[j][None]})
        grids.append(g)
    g=np.stack(grids)
    max_errors['native_or_63']=float(np.max(np.abs(res['grid']-g)))
    hist=pixels(g)
    if method=='P':
        # Audit sort independently, including flat-index tie order, and score multiset.
        ar=res['anchor'].ravel()
        br=pixels(res['grid']).ravel()
        idx=np.lexsort((np.arange(len(br)),ar,br))
        expected=np.empty_like(ar)
        expected[idx]=np.sort(ar)
        require(np.array_equal(expected,res['pixels'].ravel()), 'BLOCKED_NUMERIC P order')
        require(np.array_equal(np.sort(ar),np.sort(res['pixels'],axis=None)), 'BLOCKED_NUMERIC P area')
        hist=fa.transfer(pixels(a_native),hist)
        max_errors['historical_P_pixel_max']=float(np.max(np.abs(res['pixels']-hist)))
        max_errors['historical_P_changed_pixels']=int(np.count_nonzero(res['pixels']!=hist))
        max_errors['B_historical_reprojection']=float(np.max(np.abs(np.stack(independent_b)-g)))
        max_errors['pixel']=float(np.max(np.abs(pixels(res['grid'])-pixels(g))))
    else:
        max_errors['pixel']=float(np.max(np.abs(res['pixels']-hist)))
    max_errors['pass']=(max_errors['distances']<=GRID_TOL and max_errors['native_or_63']<=GRID_TOL
                        and max_errors['pixel']<=PIXEL_TOL and max_errors.get('B_historical_reprojection',0)<=GRID_TOL)
    return max_errors
