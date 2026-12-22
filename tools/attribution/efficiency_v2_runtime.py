"""TASK-021 recovery v2: selected RGB only, fixed full batches and traceable banks."""
import hashlib
import io
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F
from torchvision.transforms import functional as TF

from . import efficiency_runtime as v1

BATCH=20
METHODS=v1.METHODS
r=v1.require


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


@dataclass(frozen=True)
class RGB:
    view: int
    lamp: int
    pixels: object


@dataclass(frozen=True)
class Feature:
    view: int
    phase: int
    lamp: int
    data: object


def decode(root, record, view, lamp, counter):
    name,size,digest,w,h=record
    p=(root/name).resolve()
    r(p.is_relative_to(root.resolve()),'BLOCKED_ASSET path')
    raw=p.read_bytes()
    counter.append((view,lamp))
    r(len(raw)==size and hashlib.sha256(raw).hexdigest()==digest,'BLOCKED_ASSET RGB digest')
    with Image.open(io.BytesIO(raw)) as im:
        r(im.size==(w,h)==(1024,1024),'BLOCKED_ASSET size')
        return RGB(view,lamp,im.convert('RGB'))


def resize(rgb):
    return RGB(rgb.view,rgb.lamp,TF.to_tensor(rgb.pixels.resize((448,448),Image.Resampling.BILINEAR)))


def selected(rows,index,groups):
    out=[]
    for s,lamps in enumerate(groups):
        for l in lamps:
            image=rows[l]
            r((image.view,image.lamp)==(index,l),'BLOCKED_BUDGET selected RGB')
            out.append((image,s))
    return out


def key(feature):
    return feature.view,feature.phase,feature.lamp


def encode(net, records, timer, trace, shapes):
    r(bool(records) and len(records)%BATCH==0,'BLOCKED_BUDGET pack size')
    answer=[]
    for i in range(0,len(records),BATCH):
        jobs=records[i:i+BATCH]
        x=timer.call('preprocess',lambda:torch.stack([
            v1.mm.shift(img.pixels[None],s)[0] for img,s in jobs]))
        x=timer.call('transfer',lambda:x.cuda())
        x=timer.call('preprocess',lambda:TF.normalize(x,[.485,.456,.406],[.229,.224,.225]))
        trace.append([(img.view,s,img.lamp) for img,s in jobs])
        shapes.append(tuple(x.shape))
        t=timer.call('encode',forward,net,x)
        for (img,s),z in zip(jobs,t):
            dx,dy=v1.mm.PHASES[s]
            answer.append(Feature(img.view,s,img.lamp,z[:32-dy,:32-dx].contiguous()))
    return answer


@torch.no_grad()
def forward(net,x):
    t=net.prepare_tokens_with_masks(x)
    for j in range(8):
        t=net.blocks[j](t)
    r(t.shape==(len(x),1029,768) and net.num_register_tokens==4,'BLOCKED_GEOMETRY tokens')
    v=F.normalize(net.norm(t)[:,5:].float(),dim=-1).half()
    r(bool(v.isfinite().all()) and bool((v.float().norm(dim=-1)-1).abs().max()<=.005),'BLOCKED_NUMERIC embedding')
    return v.reshape(-1,32,32,768)


@dataclass(frozen=True)
class Block:
    view: int
    phase: int
    lamps: tuple
    shape: tuple
    gamma: float
    bytes: int
    sha256: str

    def public(self):
        return dict(view=self.view,phase=self.phase,lamps=list(self.lamps),shape=list(self.shape),
                    gamma=self.gamma,bytes=self.bytes,sha256=self.sha256)


def view_plan(assets,c,m):
    return [v1.phase_groups(m,assets.selections(c,j)[m]) for j in range(12)]


def bank_view(net, root, rows, j, groups, timer=None):
    r(len(rows)==18,'BLOCKED_ROLE fit')
    if timer is None:
        timer=v1.Timer()
    images,reads=[],[]
    for row in rows:
        images.append([resize(decode(root,row[10*j+l],j,l,reads)) for l in range(10)])
    trace,shapes=[],[]
    # Phase, then frozen fit record, then lamp. Fit records carry no public identifier.
    queue=[(row[l],s) for s,lamps in enumerate(groups) for row in images for l in lamps]
    features=encode(net,queue,timer,trace,shapes)
    flat=[key(f) for f in features]
    expected=[(j,s,l) for s,lamps in enumerate(groups) for _ in rows for l in lamps]
    r(flat==expected and [k for z in trace for k in z]==flat and len(reads)==180,
      'BLOCKED_BUDGET fit feature order')
    blocks={}
    i=0
    for s,ls in enumerate(groups):
        if ls:
            n=18*len(ls)
            part=features[i:i+n]
            actual=tuple(f.lamp for f in part[:len(ls)])
            z=torch.stack([f.data for f in part]).reshape(18,len(ls),*part[0].data.shape).cpu()
            blocks[s]=(actual,z)
            i+=n
    return blocks,trace,shapes


def serialize(directory,j,blocks,gammas):
    receipts=[]
    for s,(actual,data) in blocks.items():
        p=v1.bank_path(directory,j,s)
        with p.open('xb') as f:
            np.save(f,data.numpy(),allow_pickle=False)
        receipts.append(Block(j,s,actual,tuple(data.shape),float(gammas[s]),p.stat().st_size,sha(p)))
    return receipts


def verify_library(directory, receipts, keyplan=None, gammas=None):
    seen=set()
    if keyplan is not None:
        expected=[(j,s,ls) for j,g in enumerate(keyplan) for s,ls in enumerate(g) if ls]
        r([(b.view,b.phase,b.lamps) for b in receipts]==expected,'BLOCKED_BUDGET native library keys')
    for b in receipts:
        ident=(b.view,b.phase)
        r(ident not in seen,'BLOCKED_BUDGET duplicate library block')
        seen.add(ident)
        p=v1.bank_path(directory,*ident)
        dx,dy=v1.mm.PHASES[b.phase]
        r(b.shape==(18,len(b.lamps),32-dy,32-dx,768),'BLOCKED_SHAPE library metadata')
        r(p.stat().st_size==b.bytes and sha(p)==b.sha256,'BLOCKED_LIBRARY digest or byte count')
        if gammas is not None:
            r(b.gamma==gammas[b.view][b.phase],'BLOCKED_LIBRARY gamma')
        x=np.load(p,mmap_mode='r',allow_pickle=False)
        r(x.dtype==np.float16 and tuple(x.shape)==b.shape,'BLOCKED_SHAPE library on disk')
        del x


def reader(directory, receipts):
    by_id={(z.view,z.phase):z for z in receipts}
    def read(j,s):
        block=by_id[j,s]
        p=v1.bank_path(directory,j,s)
        with p.open('rb') as f:
            import os
            size=os.fstat(f.fileno()).st_size
            r(size==block.bytes,'BLOCKED_LIBRARY byte count at open')
            arr=np.load(f,allow_pickle=False)
        r(arr.dtype==np.float16 and tuple(arr.shape)==block.shape,'BLOCKED_SHAPE library at open')
        return block, torch.from_numpy(arr).cuda()
    return read


def assert_match_keys(query, block, expected):
    keys=[key(f) for f in query]
    expected=list(expected)
    actual_ref=[(block.view,block.phase,l) for l in block.lamps]
    r(keys==actual_ref==expected,'BLOCKED_BUDGET matching keys')


def actual_match(query, block, data, expected):
    assert_match_keys(query,block,expected)
    # One real query; fixed two-row CUDA matmul layout with a zero sentinel row.
    # A trailing single lamp also gets a zero lane. Padded outputs never participate
    # in reductions or decisions over real lamps. No extra image/feature is encoded.
    q=v1.unit(torch.stack([f.data for f in query]))[None]
    b=v1.unit(data)
    l=q.shape[1]
    q2=torch.cat((q,torch.zeros_like(q)),dim=0)
    if l%2:
        q2=torch.cat((q2,torch.zeros_like(q2[:,:1])),dim=1)
        b=torch.cat((b,torch.zeros_like(b[:,:1])),dim=1)
    dist,avg=v1.match(q2,b,block.gamma)
    dist=np.ascontiguousarray(dist[:1,:l])
    avg=avg[:1] if l%2==0 else dist.mean(1)
    return dist,avg


def verify_trace(method, plan, reads, trace, shapes, match, refs):
    all_keys=[(j,s,l) for j,gs in enumerate(plan) for s,ls in enumerate(gs) for l in ls]
    groups=[(j,s,list(ls)) for j,gs in enumerate(plan) for s,ls in enumerate(gs) if ls]
    r(reads==[(j,l) for j in range(12) for l in range(10)],'BLOCKED_BUDGET actual reads')
    r([k for b in trace for k in b]==all_keys and
      all(len(b)==BATCH for b in trace) and shapes==[(BATCH,3,448,448)]*len(trace),
      'BLOCKED_BUDGET actual encoder trace')
    r(match==groups and [(b.view,b.phase,list(b.lamps)) for b in refs]==groups,
      'BLOCKED_BUDGET actual matcher/library trace')
    r(len(all_keys)==12*sum(v1.EXPECTED[method]),'BLOCKED_BUDGET total')


def run_item(net, root, rows, plan, gammas, load, method, diagnostic=False, audit=False):
    r(len(rows)==120 and len(plan)==len(gammas)==12,'BLOCKED_ROLE one 12-view item')
    t=v1.Timer(diagnostic)
    reads=[]
    trace=[]
    shapes=[]
    refs=[]
    matched=[]
    grids=[]
    anchors=[]
    maps_list=[]
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    device_free_before,device_total=torch.cuda.mem_get_info()
    start=v1.clock()
    queue=[]
    for j,g in enumerate(plan):
        decoded=t.call('io',lambda:[decode(root,rows[10*j+l],j,l,reads) for l in range(10)])
        imgs=t.call('preprocess',lambda:[resize(img) for img in decoded])
        queue.extend(selected(imgs,j,g))
    features=encode(net,queue,t,trace,shapes)
    del queue,imgs,decoded
    slot={key(f):f for f in features}
    r(len(slot)==len(features),'BLOCKED_BUDGET duplicate encoded keys')
    for j,g in enumerate(plan):
        maps={}
        avgs={}
        for s,ls in enumerate(g):
            if ls:
                block,bank=t.call('reference',load,j,s)
                r(block.gamma==gammas[j][s],'BLOCKED_LIBRARY runtime gamma')
                refs.append(block)
                query=[slot.pop((j,s,l)) for l in ls]
                expected=[(j,s,l) for l in ls]
                maps[s],avgs[s]=t.call('match',actual_match,query,block,bank,expected)
                matched.append((query[0].view,query[0].phase,[f.lamp for f in query]))
                del bank
        grids.append(t.call('fusion',v1.fuse,method,g,maps,avgs))
        if method=='P':
            anchors.append(avgs[0][0])
        if audit:
            maps_list.append(maps)
    r(not slot,'BLOCKED_BUDGET unused encoding')
    g=np.stack(grids)
    out=t.call('fusion',v1.pixels,g)
    a=None
    if method=='P':
        a=t.call('fusion',v1.pixels,np.stack(anchors))
        out=t.call('sort',v1.fa.transfer,a,out)
    torch.cuda.synchronize()
    seconds=v1.elapsed(start)
    device_free_after,_=torch.cuda.mem_get_info()
    verify_trace(method,plan,reads,trace,shapes,matched,refs)
    r(out.shape==(12,224,224) and bool(np.isfinite(out).all()),'BLOCKED_NUMERIC output')
    return dict(seconds=seconds,grid=g,pixels=out,anchor=a,distances=maps_list,diagnostic=t.seconds,
                trace=dict(reads=len(reads),encoded=sum(len(b) for b in trace),
                           encode_batches=trace,batch_shapes=shapes,match_keys=matched,
                           reference_keys=[(b.view,b.phase,list(b.lamps)) for b in refs],
                           reference_blob_sha256=[b.sha256 for b in refs],
                           reference_sizes=[b.bytes for b in refs],
                           referenced_bytes=sum(b.bytes for b in refs),
                           device_free_before=device_free_before,device_free_after=device_free_after,
                           device_total=device_total,
                           allocated=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved()))
