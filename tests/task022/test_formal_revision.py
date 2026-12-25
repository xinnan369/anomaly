"""Synthetic-only tests for approved TASK-022 revision (no actual dataset/CUDA)."""
import json, tempfile, unittest, hashlib, tarfile, io as bio
from pathlib import Path
from unittest.mock import patch
import numpy as np
from PIL import Image
from tools.task022 import io,statistics as st,custody,stage_public,design
from tools.attribution.phase_revised_metrics import region_histograms_bound,MetricBlocked
class FormalRevision(unittest.TestCase):
    def fixture(self):
        a=np.arange(224*224,dtype=np.float32).reshape(224,224)/np.float32(224*224)
        z=np.stack([a,a]);y=np.array([0,1]);w=np.array([[1,1],[2,0],[0,2],[1,1]],np.int32)
        return z,y,w
    def test_defined_zero_and_nonzero_preserve_AP(self):
        z,y,w=self.fixture();m=np.zeros(z.shape,bool);m[1,:4,:4]=True
        with np.errstate(invalid="ignore"):res,draw=st.metrics(z,m,y,0.,w)
        self.assertEqual(res["aupro"]["status"],"OK")
        self.assertEqual(res["aupro"]["zero_cut_receipt"]["status"],"DEFINED_ZERO_CUT")
        self.assertEqual(res["aupro"]["AUPRO30"],0.);self.assertEqual(res["aupro"]["AUPRO05"],0.)
        self.assertAlmostEqual(res["ap_fraction"],st.direct_ap(z,m),places=14)
        m[:]=False;m[1].flat[int(np.argmax(z[1]))]=True
        r,_=st.metrics(z,m,y,0.,w);self.assertEqual(r["aupro"]["status"],"OK");self.assertNotIn("zero_cut_receipt",r["aupro"])
        self.assertGreater(r["aupro"]["AUPRO30"],0)
    def test_unrelated_nonfinite_and_undefined(self):
        z,y,w=self.fixture();m=np.zeros(z.shape,bool);m[1,0,0]=True
        def broken(*a,**k):raise MetricBlocked("official ADEval curve integral mismatch",{"invented":True})
        with patch("tools.attribution.phase_revised_metrics.region_histograms_bound",side_effect=broken):
            r,dr=st.metrics(z,m,y,0.,w);self.assertEqual(r["aupro"]["status"],"BLOCKED_METRIC");self.assertAlmostEqual(r["ap_fraction"],st.direct_ap(z,m))
        r,_=st.metrics(z,np.zeros_like(m),y,0.,w);self.assertEqual(r["aupro"]["status"],"UNDEFINED");self.assertIsNone(r["ap_fraction"])
        r,_=st.metrics(z,np.ones_like(m),np.ones(2,dtype=int),0.,w);self.assertEqual(r["aupro"]["status"],"UNDEFINED");self.assertEqual(r["ap_fraction"],1.)
    def test_bad_histogram_not_corrected(self):
        z,y,w=self.fixture();m=np.zeros(z.shape,bool);m[1,:4,:4]=True
        def bad(*a,**kw):
            try:region_histograms_bound(*a,**kw)
            except MetricBlocked as e:
                e.receipt["cut"]["right"][1]=.1
                raise
        with patch("tools.attribution.phase_revised_metrics.region_histograms_bound",side_effect=bad),np.errstate(invalid="ignore"):
            r,_=st.metrics(z,m,y,0.,w);self.assertEqual(r["aupro"]["status"],"BLOCKED_METRIC")
    def test_role_binding_and_extra_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);root=p/"data";state=p/"state";root.mkdir();state.mkdir()
            c=design.CLASSES[0];dst=root/c/"test_public"/"data";dst.mkdir(parents=True);(dst/"000_image_0.png").touch()
            with self.assertRaisesRegex(ValueError,"unexpected"):custody.exact_names(root,c,{"000_image_1.png"})
            custody.exact_names(root,c,{"000_image_0.png"})
            normal={"dataset_path_digest":io.state_id(root),"state_id":io.state_id(state),"release_digest":"r"}
            obj=dict(role="PUBLIC_RGB_ONLY",code="a",normal_sha256="n",dataset_path_digest=io.state_id(root),state_id=io.state_id(state),release_digest="r",archive_sha_matches=10,classes={c:{} for c in design.CLASSES})
            custody.base(obj,root,state,normal,{"normal_sha256":"n"},"a","PUBLIC_RGB_ONLY")
            obj["release_digest"]="wrong"
            with self.assertRaisesRegex(ValueError,"binding"):custody.base(obj,root,state,normal,{"normal_sha256":"n"},"a","PUBLIC_RGB_ONLY")
    def test_synthetic_tar_rgb_whitelist_then_label_whitelist(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);root=p/"data";root.mkdir();c=design.CLASSES[0];arc=p/"fictional.tar"
            def png(color,mode):
                f=bio.BytesIO();Image.new(mode,(224,224),color).save(f,format="PNG");return f.getvalue()
            def add(tf,name,b):
                q=tarfile.TarInfo(name);q.size=len(b);tf.addfile(q,bio.BytesIO(b))
            with tarfile.open(arc,"w",format=tarfile.USTAR_FORMAT) as tf:
                for i in range(50):
                    sid=f"{i:03}"
                    for light in range(6):add(tf,f"Eyecandies/{c}/test_public/data/{sid}_image_{light}.png",png((i,light,1),"RGB"))
                    for key in custody.SUFFIXES:add(tf,f"Eyecandies/{c}/test_public/data/{sid}_{key}",b"anomalous: false\n" if key=="metadata.yaml" else png(0,"L"))
                    add(tf,f"Eyecandies/{c}/test_public/data/{sid}_depth.png",b"forbidden auxiliary")
                add(tf,f"Eyecandies/{c}/test_private/data/secret_image_0.png",b"forbidden private")
            pin={"size_bytes":arc.stat().st_size,"sha256":io.sha(arc)}
            rows,_=stage_public.extract(arc,c,"rgb",root,pin,set())
            self.assertEqual(len(rows),50);self.assertEqual(len(list((root/c/"test_public"/"data").iterdir())),300);self.assertFalse((root/c/"test_private").exists())
            lab,_=stage_public.extract(arc,c,"labels",root,pin,set(),rows)
            self.assertEqual(len(lab),50);self.assertEqual(len(list((root/c/"test_public"/"data").iterdir())),600);self.assertFalse((root/c/"test_private").exists())
            self.assertEqual(set(lab["000"]),set(custody.SUFFIXES))
    def test_stage_denies_absent_committed_freeze(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);(p/"dataset").mkdir();(p/"state").mkdir();(p/"src").mkdir()
            with patch.object(io,"frozen",return_value="a"),patch.object(io,"RESULT",p):
                with self.assertRaisesRegex(ValueError,"committed formal freeze"):stage_public.main(["--stage","rgb","--job",str(p),"--source",str(p/"src")])
