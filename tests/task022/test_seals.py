import json, tempfile, unittest
from pathlib import Path
from unittest.mock import patch,MagicMock
import numpy as np
from tools.task022 import io,design as d,predict,score,inference
class Gates(unittest.TestCase):
    def test_deny_private_and_aux_names(self):
        with tempfile.TemporaryDirectory() as x:
            for role in ("test_private","../test_public","depth"):
                with self.assertRaises(ValueError):io.rawdir(x,d.CLASSES[0],role)
            with self.assertRaises(ValueError):io.rgb(x,d.CLASSES[0],"test_public","../007")
    def test_allowlist_and_canonical_duplicate(self):
        with tempfile.TemporaryDirectory() as x:
            root=Path(x);p=root/d.CLASSES[0]/"test_public"/"data";p.mkdir(parents=True)
            for i in range(50):
                for k in range(6):(p/f"{i:03}_image_{k}.png").touch()
            (p/"000_mask.png").touch();(p/"040_depth.png").touch()
            self.assertEqual(list(io.members(root,d.CLASSES[0],"test_public")),list(range(50)))
            (p/"0_image_2.png").touch()
            with self.assertRaisesRegex(ValueError,"duplicate"):io.members(root,d.CLASSES[0],"test_public")
    def test_incomplete_arm(self):
        with tempfile.TemporaryDirectory() as x:
            p=Path(x)/d.CLASSES[0]/"test_public"/"data";p.mkdir(parents=True)
            for i in range(50):
                for k in range(6-int(i==49)):(p/f"{i}_image_{k}.png").touch()
            with self.assertRaisesRegex(ValueError,"six-light"):io.members(x,d.CLASSES[0],"test_public")
    def test_same_size_wrong_light_rejected(self):
        with tempfile.TemporaryDirectory() as x:
            a,b=Path(x)/"000_image_2.png",Path(x)/"000_image_3.png"
            a.write_bytes(b"aaaa");b.write_bytes(b"bbbb");hashes=[io.sha(z) for z in (a,b)]
            self.assertEqual(io.verified_bytes(a,hashes[0]),b"aaaa")
            with self.assertRaisesRegex(ValueError,"reordered"):io.verified_bytes(b,hashes[0])
    def test_links_cannot_escape(self):
        with tempfile.TemporaryDirectory() as x:
            p=Path(x);(p/"a").mkdir(); (p/"a"/"trick").symlink_to(p)
            with self.assertRaisesRegex(ValueError,"linked"):io.below(p,"a","trick")
    def test_no_overwrites_private_identity_digests(self):
        with tempfile.TemporaryDirectory() as x:
            p=Path(x)/"seal.json";io.write(p,{"a":1})
            with self.assertRaises(FileExistsError):io.write(p,{"a":2})
            reg=set(); hs=[io.digest(i) for i in range(6)];io.add_identity(reg,hs)
            with self.assertRaisesRegex(ValueError,"duplicate"):io.add_identity(reg,hs[::-1])
    def test_state_is_not_asset_or_repo(self):
        with tempfile.TemporaryDirectory() as x:
            p=Path(x); (p/"d").mkdir()
            with self.assertRaises(ValueError):io.workspace(p/"d",p/"d"/"outputs")
    def test_release_missing_integrity(self):
        with tempfile.TemporaryDirectory() as x:
            p=Path(x)/"receipt.json";io.write(p,{"dataset":"unexpected"})
            with self.assertRaises(ValueError):io.release(p)
    def test_predict_stops_before_RGB_on_unsealed_attempt(self):
        with tempfile.TemporaryDirectory() as x:
            p=Path(x);root=p/"data";root.mkdir();st=p/"state";st.mkdir();(st/"public-prediction"/d.CLASSES[0]).mkdir(parents=True)
            rel={"fp":10};n={"dataset_path_digest":io.state_id(root),"release_digest":io.digest(rel),"categories":{c:dict(cuts={"A6":1},design={"category":c}) for c in d.CLASSES},"identity_fingerprints":[]}
            args=["--dataset",str(root),"--state",str(st),"--binding","NA","--upstream","NA","--weights","NA"]
            with patch.object(io,"frozen",return_value="f"),patch.object(io,"normal_guard",return_value=(n,{"normal_sha256":"n"})),patch.object(io,"healthy"),patch.object(io,"release",return_value=rel),patch.object(io,"members",side_effect=AssertionError):
                with self.assertRaisesRegex(ValueError,"INTERRUPTED"):predict.main(args)
    def test_score_fails_before_any_label_on_incomplete_seal(self):
        with tempfile.TemporaryDirectory() as x:
            p=Path(x);r=p/"dataset";s=p/"state";r.mkdir();s.mkdir()
            io.write(s/"public-prediction/complete.json",dict(code="f",normal="n",seals={},public_items=0))
            with patch.object(io,"frozen",return_value="f"),patch.object(io,"normal_guard",return_value=({},{"normal_sha256":"n"})),patch.object(score,"label",side_effect=AssertionError):
                with self.assertRaisesRegex(ValueError,"all class seals"):score.main(["--dataset",str(r),"--state",str(s),"--binding","NA"])
    def test_changed_version_partial_seal(self):
        with tempfile.TemporaryDirectory() as x:
            p=Path(x);io.write(p/"seal.json",{"class":d.CLASSES[0],"code":"bad","normal_sha256":"n","rows":[]})
            with self.assertRaisesRegex(ValueError,"seal mismatch"):predict.verify_class(p,"f","n",d.CLASSES[0])
    def test_real_native_queries_only_requested_groups(self):
        import sys
        calls=[]
        class Q:
            def repeat(self,*args):return self
        def choose(_,__,p,ls):
            calls.extend((i,p) for i in ls)
            return np.zeros((len(ls),3,3,1),np.float32)
        def matcher(_,bank,scale,loo):
            n=int(scale);hh=32-int(n in (2,3));ww=32-int(n in (1,3))
            return np.zeros((2,3,hh,ww),np.float32),np.zeros((2,hh,ww),np.float32)
        keys=d.cut((1,2,3)); bank={p:np.zeros((18,6,1,1,1)) for p in d.PHASES}
        with patch.dict(sys.modules,{"torch":MagicMock()}),patch.object(inference,"features",choose),patch.object(inference,"unit",return_value=Q()),patch.object(inference,"match",matcher):
            raw,avg=inference.native(None,None,bank,dict(zip(d.PHASES,range(4))),keys)
        self.assertEqual(tuple(raw),keys);self.assertEqual(set(calls),set(keys));self.assertEqual(len(calls),12);self.assertIsNone(avg)
