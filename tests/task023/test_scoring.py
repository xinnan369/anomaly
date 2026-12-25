import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
from tools.task023 import score,scoring


def brute(x,m,w):
    """Replicate whole objects, sort full weighted population, integrate ties."""
    vals=np.concatenate([np.tile(a.ravel(),n) for a,n in zip(x,w)])
    flags=np.concatenate([np.tile(a.ravel(),n) for a,n in zip(m,w)])
    p=flags.sum()
    if not p:return np.nan
    last=0; ap=0.
    for cut in np.unique(vals)[::-1]:
        k=vals>=cut; tp=(flags&k).sum()
        ap+=(tp-last)/p*tp/k.sum();last=tp
    return ap


class MetricTests(unittest.TestCase):
    def test_exact_ties_weighted_bootstrap(self):
        for i in range(25):
            rng=np.random.default_rng(i)
            x=rng.integers(-2,4,size=(8,2,4,5)).astype("float32")
            m=rng.random(x.shape)<.15;m[:4]=False
            y=np.r_[np.zeros(4),np.ones(4)]
            w=scoring.paired_weights(y,rng,draws=25)
            k,p,t=scoring.ap_tables(x,m)
            actual=scoring.ap_draws(p,t,w)
            expected=np.array([brute(x,m,r) for r in w])
            np.testing.assert_allclose(actual,expected,rtol=0,atol=2e-15,equal_nan=True)
            np.testing.assert_array_equal(w[:,:4].sum(1),4);np.testing.assert_array_equal(w[:,4:].sum(1),4)

    def test_tied_near_strict_risk_and_tiny(self):
        x=np.zeros((2,1,16,16),np.float32);m=np.zeros_like(x,bool)
        m[1,0,4,4]=True;m[1,0,5,5]=True # diagonal = one region
        x[1,0,4,4]=2;x[1,0,5,5]=2;x[1,0,4,5]=2
        x[0,0,0,0]=2
        w=np.ones((1,2),np.int32)
        ap,risk,near=scoring.evaluate_method(x,m,[0,1],2.,w)
        self.assertAlmostEqual(ap[0],.5)
        self.assertEqual(risk["tp"],0);self.assertEqual(risk["fp"],0)
        self.assertEqual(risk["regions"],1);self.assertEqual(risk["tiny_regions"],1)
        self.assertEqual(risk["normal_bg"],256);self.assertEqual(risk["abnormal_bg"],254)
        for record in near:
            self.assertEqual(record["actual_recall"],1)
            self.assertEqual(record["fp"],1)
        _,risk,_=scoring.evaluate_method(x,m,[0,1],1.,w)
        self.assertEqual(risk["normal_fp"],1);self.assertEqual(risk["abnormal_fp"],1)
        self.assertEqual(risk["tiny_PRO"],1.)

    def test_empty_positive_undefined(self):
        x=np.zeros((2,1,4,4),np.float32);m=np.zeros_like(x,bool)
        ap,risk,near=scoring.evaluate_method(x,m,[0,1],0,np.ones((1,2)))
        self.assertTrue(np.isnan(ap[0]));self.assertIsNone(risk["fixed_recall"])
        self.assertTrue(all(i["actual_recall"] is None and i["near_fpr"] is None for i in near))
        self.assertEqual(scoring.population(m,np.array([0,1]))["empty_abnormal_specimens"],1)

    def test_aupro_missing_runtime_explicit_block(self):
        import sys
        with patch.dict(sys.modules,{"torch":None}):
            receipt=scoring.verify_adeval()
        self.assertEqual(receipt["status"],"BLOCKED_IMPLEMENTATION_UNVERIFIED")
        output=scoring.official_aupro_point(None,None,receipt)
        self.assertEqual(output["AUPRO30"]["status"],"BLOCKED")
        self.assertIsNone(output["AUPRO05"]["value"])

    def test_macro_preregistered_strict(self):
        result={}
        for c in scoring.CLASSES:
            result[c]={n:np.full(11,.5) for n in scoring.METHODS}
            result[c]["C20"][:]=.51
        rows=scoring.summary(result)
        self.assertEqual(rows["C20-B"]["verdict"],"PASS")
        self.assertEqual(rows["C20-B40"]["verdict"],"PASS")
        self.assertEqual(rows["C20-R20"]["verdict"],"DESCRIPTIVE")
        self.assertEqual(len(rows["C20-B"]["leave_one_pp"]),10)
        result["Bird"]["B"][:]=np.nan
        self.assertEqual(scoring.summary(result)["C20-B"]["verdict"],"INCONCLUSIVE_UNDEFINED")


class SealTests(unittest.TestCase):
    def test_tampered_whitelist_fails_before_label_read(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            def file(name,content):
                p=root/name;p.write_text(content)
                return {"path":name,"sha256":score.sha(p)}
            receipts={n:file(n,"PASS") for n in ("fit","cal","dev","probe")}
            freeze=dict(schema="task023-scoring-freeze-v1", normal_gates="PASS",resource_probe="PASS",
                        backbone="dinov2_vits14_reg",geometry=[12,224,224],map_resize="bilinear",
                        mask_resize="nearest",producer_commit_sha="a"*40,receipts=receipts,
                        cuts={c:dict.fromkeys(score.CUTS,0.) for c in scoring.CLASSES},
                        score_attempt_dir="score",score_budget_seconds=60)
            f=file("freeze.json",json.dumps(freeze))
            (root/"prediction").mkdir()
            i=file("prediction/prediction-index.json",json.dumps({}))
            args=SimpleNamespace(freeze=root/f["path"],freeze_sha256=f["sha256"],
                                 index=root/i["path"],index_sha256=i["sha256"],
                                 labels=root/"DO-NOT-READ",labels_sha256="b"*64,out=root/"score")
            # Pure fixture is not authorized by a Git-tracked normal release.
            with patch.object(score,"verify_authorized_freeze",side_effect=ValueError("not tracked")):
                with patch.object(score,"label_inputs",side_effect=AssertionError("label access before authority")):
                    with self.assertRaisesRegex(ValueError,"not tracked"): score.run(args)
            self.assertFalse((root/"score").exists())
            with patch.object(score,"verify_authorized_freeze",return_value=None):
                with patch.object(score,"label_inputs",side_effect=AssertionError("label read too early")):
                    with self.assertRaises((ValueError,KeyError)): score.run(args)
            evidence=json.loads((root/"score/attempt.json").read_text())
            self.assertEqual(evidence["status"],"FAILED_RETAINED")
            with patch.object(score,"verify_authorized_freeze",return_value=None):
                with self.assertRaises(FileExistsError):score.run(args)

    def test_label_pack_rejects_missing_failed_or_wrong_identity_before_labels(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); pack=root/"labels-pack";pack.mkdir()
            args=SimpleNamespace(labels=pack/"labels.json",labels_sha256="a"*64,
                                 freeze_sha256="b"*64,index_sha256="c"*64)
            receipts={}
            for name in ("fit","cal","dev","probe"):
                p=root/name;p.write_text(json.dumps({"task_key_commitment_sha256":"d"*64}))
                receipts[name]={"path":name,"sha256":score.sha(p)}
            f={"producer_commit_sha":"e"*40,"receipts":receipts}
            kwargs=dict(schema="task023-label-preparation-v1",status="PASS",freeze_sha256=args.freeze_sha256,
                        prediction_index_sha256=args.index_sha256,label_manifest_sha256=args.labels_sha256,
                        producer_commit_sha=f["producer_commit_sha"],source_manifest_sha256="f"*64,
                        task_key_commitment_sha256="d"*64,source_geometry=[1024,1024],eval_geometry=[224,224],
                        mask_resize="nearest",nearest_backend="Pillow.Image.Resampling.NEAREST",
                        fusion="per-lamp resize then binary OR",population=score.LABEL_POPULATION,
                        expected_population=score.LABEL_POPULATION)
            with self.assertRaisesRegex(ValueError,"missing label preparation proof"):
                score.verify_label_pack(root/"freeze.json",f,args)
            pp=pack/"proof.json"
            for field,value in (("status","FAILED_RETAINED"),("prediction_index_sha256","0"*64),
                                ("task_key_commitment_sha256","0"*64)):
                pp.write_text(json.dumps(dict(kwargs,**{field:value})))
                with self.assertRaises(ValueError):score.verify_label_pack(root/"freeze.json",f,args)
            pp.write_text(json.dumps(kwargs))
            # Successful proof validation does not require opening the label manifest.
            self.assertEqual(score.verify_label_pack(root/"freeze.json",f,args),score.sha(pp))
            self.assertFalse(args.labels.exists())

    def test_complete_index_checks_last_class_before_masks(self):
        from tools.task023.mechanism import FIELDS
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); cls=("Bird","Car"); records={}; diagnostic_seals={}; class_seals={}
            shape=(2,1,2,2)
            for i,c in enumerate(cls):
                methods={}; unit=root/c;unit.mkdir()
                for j,name in enumerate(scoring.METHODS):
                    p=unit/f"{name}.npy";np.save(p,np.full(shape,j,dtype="float32"))
                    methods[name]={"path":f"{c}/{p.name}","sha256":score.sha(p)}
                records[c]={"ids":[f"{i*2+k:064x}" for k in range(2)],"methods":methods}
                rows=[dict(i=k,j=0,**dict.fromkeys(FIELDS,0.)) for k in range(2)]
                dp=unit/"diagnostics.json";dp.write_text(json.dumps({"rows":rows}))
                diagnostic_seals[c]={"path":f"{c}/diagnostics.json","sha256":score.sha(dp)}
                sp=unit/"class-seal.json";sp.write_text(json.dumps(dict(**records[c],producer_commit_sha="b"*40,
                  freeze_sha256="a"*64,source_catalog_sha256="c"*64,diagnostics_sha256=score.sha(dp))))
                class_seals[c]={"path":f"{c}/class-seal.json","sha256":score.sha(sp)}
            idx=dict(schema="task023-predictions-v1",freeze_sha256="a"*64,producer_commit_sha="b"*40,classes=records,
                     source_catalog_sha256="c"*64,diagnostic_seals=diagnostic_seals,class_seals=class_seals)
            p=root/"index.json";p.write_text(json.dumps(idx));digest=score.sha(p)
            with patch.object(score,"CLASSES",cls), patch.object(score,"class_shape",lambda c:shape):
                got,maps,diags=score.prediction_inputs(p,digest,"a"*64,{"producer_commit_sha":"b"*40})
                self.assertEqual(set(maps),set(cls)); self.assertEqual(got,idx);self.assertEqual(set(diags),set(cls))
                dp=root/"Car/diagnostics.json"; old=dp.read_bytes();dp.write_text("{}")
                with self.assertRaisesRegex(ValueError,"file hash mismatch"):
                    score.prediction_inputs(p,digest,"a"*64,{"producer_commit_sha":"b"*40})
                dp.write_bytes(old)
                np.save(root/"Car/B40.npy",np.ones(shape,np.float32))
                with self.assertRaisesRegex(ValueError,"file hash mismatch"):
                    score.prediction_inputs(p,digest,"a"*64,{"producer_commit_sha":"b"*40})

if __name__=="__main__":unittest.main()
