import dataclasses
import tempfile
import unittest
from pathlib import Path
import numpy as np
from tools.task023.baseline_adapter import (Asset, Registration, UPSTREAM, PREPROCESS, Slot, RoleIndex, index_sha, digest, canonical, DemoCallback, synthetic_view, real_author_bridge, NativeScore, fuse)

def identity(i):return digest(str(i).encode())
def s(i,v,l,role="fit"):
    payload=(str(i)+":"+str(v)+":"+str(l)).encode()
    return Slot("Bird",identity(i),v,l,role,"normal" if role!="seen-rgb" else "unavailable",digest(payload),len(payload),16,16)
def fixture():
    fit=[s(i,v,l) for i in range(18) for v in range(12) for l in range(1,11)]
    query=[s(20,0,l,"development") for l in range(1,11)]
    order={"Bird":tuple(identity(i) for i in range(18))}
    slots=fit+query
    idx=RoleIndex(slots,order,index_sha(slots,order))
    lookup={r.image_sha256:(str(i)+":"+str(v)+":"+str(l)).encode() for i in list(range(18))+[20] for v in range(12) for l in range(1,11) for r in [s(i,v,l)]}
    return idx,query,lambda r:lookup[r.image_sha256]
class TestBaselineAdapter(unittest.TestCase):
    def test_patchcore_bank(self):
        idx,q,_=fixture()
        for l in range(1,11):
            rr=idx.bank_slots("PatchCore","Bird",0,l)
            self.assertEqual(len(rr),18)
            self.assertTrue(all(x.view==0 and x.lamp==l for x in rr))
    def test_anomalydino_one_shot(self):
        idx,_,_=fixture()
        identity0=idx.bank_slots("AnomalyDINO","Bird",0,1)[0].identity
        for v in range(12):
            for l in range(1,11):
                rr=idx.bank_slots("AnomalyDINO","Bird",v,l)
                self.assertEqual(len(rr),1);self.assertEqual(rr[0].identity,identity0)
    def test_binding_and_wrong_label(self):
        idx,q,read=fixture()
        with self.assertRaises(ValueError):idx.read(dataclasses.replace(q[0],category="Car"),read)
        with self.assertRaises(ValueError):idx.read(dataclasses.replace(q[0],label="anomaly"),read)
        with self.assertRaises(ValueError):idx.read(q[0],lambda _:b"wrong")
        with self.assertRaises(ValueError):idx.query_view("PatchCore","Bird",q[0].identity,0,"development",q[:1]+q[:-1])
        with self.assertRaises(ValueError):idx.query_view("PatchCore","Bird",q[0].identity,0,"development",[q[1],q[0]]+q[2:])
    def test_scalar_not_map_max(self):
        idx,q,read=fixture(); cb=DemoCallback(identity(999),idx.sha,"PatchCore")
        a,z=synthetic_view(idx,cb,"Bird",q[0].identity,0,q,read)
        self.assertEqual(a.shape,(224,224));self.assertEqual(z,5.5)
        self.assertNotEqual(float(a.max()),z)
    def test_cropped_or_wrong_receipt(self):
        idx,q,_=fixture();reg=identity(999)
        outs=[NativeScore(np.ones((2,2)),1.,(0,0,r.width,r.height),reg,idx.sha,r) for r in q]
        with self.assertRaises(ValueError):fuse(q,[dataclasses.replace(outs[0],support=(1,1,16,16))]+outs[1:],reg,idx.sha)
        with self.assertRaises(ValueError):fuse(q,[dataclasses.replace(outs[0],registration_sha=identity(998))]+outs[1:],reg,idx.sha)
    def test_offline_assets_and_real_bridge_block(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            files=[]
            for name in ("author_source","model_weight"):
                raw=name.encode();p=root/name;p.write_bytes(raw)
                files.append(Asset(name,name,len(raw),digest(raw),"synthetic-test-only"))
            method="PatchCore";reg=Registration(method,*UPSTREAM[method],PREPROCESS[method],tuple(files))
            h=digest(canonical(reg.public_identity()))
            with self.assertRaises(NotImplementedError):real_author_bridge(reg,root,h)
            with self.assertRaises(ValueError):real_author_bridge(dataclasses.replace(reg,online_weights=True),root,h)
            with self.assertRaises(ValueError):real_author_bridge(dataclasses.replace(reg,revision="x"*40),root,h)
            (root/"model_weight").write_bytes(b"tamper")
            with self.assertRaises(ValueError):real_author_bridge(reg,root,h)
if __name__=="__main__":unittest.main()
