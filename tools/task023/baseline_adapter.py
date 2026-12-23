"""TASK-023 controlled baseline boundary (offline only; no verified author bridge).

This module does NOT implement PatchCore or AnomalyDINO themselves. It registers
frozen author identity/assets, validates a preregistered role-only slot index,
and adapts verified native scores. Demo callback outputs are not scientific
results. Real registration deliberately fails until an author module bridge and
independent parity receipt are reviewed and integrated; no fallback is allowed.
"""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import json
import re
from types import MappingProxyType
from typing import Callable
import numpy as np

CLASSES=tuple("Bird Car Cube Dice Doll Holder Motor Ring Teapot Tube".split())
UPSTREAM=MappingProxyType({
    "PatchCore":("amazon-science/patchcore-inspection","fcaa92f124fb1ad74a7acf56726decd4b27cbcad"),
    "AnomalyDINO":("dammsi/AnomalyDINO","dd35b0f1f6ff6146d196fe4efd3457a58ebcb1e0"),
})
PREPROCESS=MappingProxyType({
    "PatchCore":("wide_resnet50_2","IMAGENET1K_V1","layer2+layer3","full_frame_no_crop","approx_greedy_0.1_seed0","nearest_1"),
    "AnomalyDINO":("dinov2_vits14_nonregister","last_tokens","448_full_frame_no_crop","agnostic","L2_normalized_k1","author_rotations_PCA","one_shot_seed0"),
})
def require(ok,msg):
    if not ok: raise ValueError(msg)
def digest(b):return sha256(b).hexdigest()
def validhex(x,n=64):return type(x) is str and re.fullmatch("[0-9a-f]{"+str(n)+"}",x) is not None
def canonical(v):return json.dumps(v,sort_keys=True,separators=(",",":"),allow_nan=False).encode()

@dataclass(frozen=True)
class Asset:
    name:str
    path:str
    size:int
    sha256:str
    approval_ref:str
    def verify(self,root):
        require(type(self.size) is int and self.size>0 and validhex(self.sha256),"asset metadata")
        require(bool(self.approval_ref),"asset not authorized")
        r=Path(root)
        require(r.is_absolute() and r.resolve(strict=True)==r,"unsafe asset root")
        p=Path(self.path)
        require(not p.is_absolute() and p.parts and all(x not in ("",".","..") for x in p.parts),"asset path")
        f=r/p
        require(f.resolve(strict=True)==f and f.is_file() and f.is_relative_to(r),"unsafe asset path")
        require(f.stat().st_size==self.size,"asset size mismatch")
        with f.open("rb") as h:
            hasher=sha256()
            for chunk in iter(lambda:h.read(1024*1024),b""):hasher.update(chunk)
        require(hasher.hexdigest()==self.sha256,"asset hash mismatch")

@dataclass(frozen=True)
class Registration:
    method:str
    repository:str
    revision:str
    preprocess:tuple
    assets:tuple
    online_weights:bool=False
    def public_identity(self):
        return {"method":self.method,"repository":self.repository,"revision":self.revision,"preprocess":list(self.preprocess),"online_weights":self.online_weights,"assets":[{"name":x.name,"size":x.size,"sha256":x.sha256,"approval_ref":x.approval_ref} for x in self.assets]}
    def verify(self,root,expected_manifest_sha):
        require(self.method in UPSTREAM,"unsupported baseline")
        require((self.repository,self.revision)==UPSTREAM[self.method],"wrong author source commit")
        require(self.preprocess==PREPROCESS[self.method],"wrong frozen preprocessing")
        require(self.online_weights is False,"online weights not allowed")
        require(type(self.assets) is tuple and len(self.assets)>=2 and len({a.name for a in self.assets})==len(self.assets),"asset list")
        require(all(type(a) is Asset for a in self.assets),"asset entry")
        require({"author_source","model_weight"}.issubset({a.name for a in self.assets}),"missing author source/model weight")
        require(validhex(expected_manifest_sha) and digest(canonical(self.public_identity()))==expected_manifest_sha,"unbound registration")
        for a in self.assets:a.verify(root)
        return expected_manifest_sha

@dataclass(frozen=True)
class Slot:
    category:str
    identity:str
    view:int
    lamp:int
    role:str
    label:str
    image_sha256:str
    image_bytes:int
    width:int
    height:int
    def key(self):return (self.category,self.identity,self.view,self.lamp,self.role)
    def validate(self):
        require(self.category in CLASSES and validhex(self.identity),"wrong class/identity")
        require(type(self.view) is int and 0<=self.view<12 and type(self.lamp) is int and 1<=self.lamp<=10,"view/lamp")
        require(self.role in ("fit","calibration","development","seen-rgb"),"role")
        require(self.label==("normal" if self.role in ("fit","calibration","development") else "unavailable"),"wrong label or forbidden test labels")
        require(validhex(self.image_sha256) and type(self.image_bytes) is int and self.image_bytes>0,"image identity")
        require(type(self.width) is int and type(self.height) is int and self.width>0 and self.height>0,"frame geometry")
    def record(self):
        self.validate()
        return dict(category=self.category,identity=self.identity,view=self.view,lamp=self.lamp,role=self.role,label=self.label,image_sha256=self.image_sha256,image_bytes=self.image_bytes,width=self.width,height=self.height)

def index_sha(slots,fit_order):
    return digest(canonical({"slots":[s.record() for s in slots],"fit_order":{c:list(v) for c,v in fit_order.items()}}))

class RoleIndex:
    """Immutable independently hash-pinned preregistration. No directory enumeration."""
    def __init__(self,slots,fit_order,expected_sha):
        slots=tuple(slots)
        order={c:tuple(v) for c,v in fit_order.items()}
        require(validhex(expected_sha) and index_sha(slots,order)==expected_sha,"unbound preregistration")
        index={}
        for s in slots:
            require(type(s) is Slot,"typed slot required");s.validate()
            require(s.key() not in index,"duplicate slot");index[s.key()]=s
        require(set(order)=={s.category for s in slots if s.role=="fit"},"fit order classes mismatch")
        for c,ids in order.items():
            require(c in CLASSES and len(ids)==len(set(ids))==18 and all(validhex(i) for i in ids),"fit identity count/order")
            actual={s.identity for s in slots if s.role=="fit" and s.category==c}
            require(actual==set(ids),"fit order membership")
            for i in ids:
                require(all((c,i,v,l,"fit") in index for v in range(12) for l in range(1,11)),"incomplete normal bank slots")
        self._index=MappingProxyType(index)
        self._order=MappingProxyType(order)
        self.sha=expected_sha
    def require(self,slot):
        require(type(slot) is Slot and slot.key() in self._index and slot==self._index[slot.key()],"slot membership/bytes/geometry mismatch")
        return slot
    def read(self,s,reader):
        self.require(s)
        payload=reader(s)
        require(type(payload) is bytes and len(payload)==s.image_bytes and digest(payload)==s.image_sha256,"wrong image payload")
        return payload
    def bank_slots(self,method,category,view,lamp):
        require(method in UPSTREAM and category in self._order,"unknown baseline or class")
        require(type(view) is int and 0<=view<12 and type(lamp) is int and 1<=lamp<=10,"bank slot")
        ids=self._order[category]
        if method=="AnomalyDINO":
            # A fresh PCG64(0) permutation of the frozen canonical class fit order.
            ids=(ids[int(np.random.Generator(np.random.PCG64(0)).permutation(len(ids))[0])],)
        return tuple(self._index[category,i,view,lamp,"fit"] for i in ids)
    def query_view(self,method,category,identity,view,role,slots):
        require(method in UPSTREAM and role in ("calibration","development","seen-rgb"),"invalid query")
        slots=tuple(slots)
        require(len(slots)==10,"must use exactly ten lamps")
        for lamp,s in enumerate(slots,1):
            self.require(s)
            require(s.key()==(category,identity,view,lamp,role),"query order/identity/class/lamp mismatch")
        return slots

@dataclass(frozen=True)
class NativeScore:
    score_map:np.ndarray
    scalar:float
    # Native map support is declared in original full-frame pixel coordinates,
    # (left,top,right,bottom), not an implicit crop or a padded input.
    support:tuple
    registration_sha:str
    index_sha:str
    query:Slot

def bilinear_full_frame(a,size=224):
    """Align corners False, full-frame resampling; the edge extension is the
    usual sampling coordinate clamp, never a repair of missing cropped pixels."""
    a=np.asarray(a,dtype=np.float64)
    require(a.ndim==2 and a.shape[0]>0 and a.shape[1]>0 and np.isfinite(a).all(),"native map shape/finiteness")
    require(type(size) is int and size>0,"output size")
    def coords(n):
        co=np.clip((np.arange(size)+.5)*n/size-.5,0,n-1)
        lo=np.floor(co).astype(int);hi=np.minimum(lo+1,n-1)
        return lo,hi,co-lo
    y0,y1,fy=coords(a.shape[0]);x0,x1,fx=coords(a.shape[1])
    top=(1-fx)[None,:]*a[y0[:,None],x0[None,:]]+fx[None,:]*a[y0[:,None],x1[None,:]]
    bottom=(1-fx)[None,:]*a[y1[:,None],x0[None,:]]+fx[None,:]*a[y1[:,None],x1[None,:]]
    return ((1-fy)[:,None]*top+fy[:,None]*bottom).astype(np.float32)

def fuse(slots,native,registration_sha,index_sha):
    slots=tuple(slots);native=tuple(native)
    require(len(slots)==len(native)==10,"ten native lamp outputs")
    require(validhex(registration_sha) and validhex(index_sha),"missing provenance")
    maps=[];scalars=[]
    first=slots[0]
    for lamp,(slot,r) in enumerate(zip(slots,native),1):
        slot.validate()
        require(slot.key()==(first.category,first.identity,first.view,lamp,first.role),"wrong/duplicate lamp")
        require((slot.width,slot.height)==(first.width,first.height),"inconsistent frame coordinates")
        require(type(r) is NativeScore and r.query==slot and r.registration_sha==registration_sha and r.index_sha==index_sha,"native result provenance mismatch")
        require(r.support==(0,0,slot.width,slot.height),"incomplete crop cannot silently pad")
        require(type(r.scalar) in (float,int,np.float32,np.float64) and np.isfinite(r.scalar),"scalar invalid")
        maps.append(bilinear_full_frame(r.score_map)); scalars.append(float(r.scalar))
    # Image score = mean of native per-frame scalar scores, not max or any
    # arbitrary scalar derived from the averaged map.
    return np.mean(np.stack(maps),axis=0,dtype=np.float64).astype(np.float32),float(np.mean(scalars))

class DemoCallback:
    """Synthetic callback only, explicitly non-author and incapable of real evidence."""
    def __init__(self,registration_sha,index_sha,method):
        require(validhex(registration_sha) and validhex(index_sha) and method in UPSTREAM,"demo binding")
        self.registration_sha=registration_sha;self.index_sha=index_sha;self.method=method
    def fit(self,slots,payloads):
        require(len(slots)==len(payloads),"demo bank membership")
        return (slots[0].category,slots[0].view,slots[0].lamp)
    def score(self,bank,slot,payload):
        require(bank==(slot.category,slot.view,slot.lamp),"wrong lamp bank")
        grid=np.zeros((2,2),dtype=np.float32);grid.flat[(slot.lamp-1)%4]=float(slot.lamp)
        return NativeScore(grid,float(slot.lamp),(0,0,slot.width,slot.height),self.registration_sha,self.index_sha,slot)

def synthetic_view(index,callback,category,identity,view,query_slots,reader):
    """Fixture-only end-to-end membership/fusion demonstration; not accepted as a real bridge."""
    require(type(callback) is DemoCallback and callback.index_sha==index.sha,"only bound synthetic callback")
    slots=index.query_view(callback.method,category,identity,view,"development",query_slots)
    outputs=[]
    for slot in slots:
        refs=index.bank_slots(callback.method,category,view,slot.lamp)
        bank=callback.fit(refs,tuple(index.read(ref,reader) for ref in refs))
        outputs.append(callback.score(bank,slot,index.read(slot,reader)))
    return fuse(slots,outputs,callback.registration_sha,index.sha)

def real_author_bridge(registration,asset_root,expected_manifest_sha):
    """Fail closed: frozen provenance can be checked, but no author native
    module parity receipt or independently reviewed bridge is available here.
    Never execute upstream CLIs, training, online weights, or label readers."""
    registration.verify(asset_root,expected_manifest_sha)
    raise NotImplementedError("native author bridge/parity receipt not available; no proxy or scientific score")
