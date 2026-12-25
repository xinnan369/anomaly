"""Synthetic only. No local dataset, actual labels, prediction files or model access."""
import ast, inspect, os, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from PIL import Image
from tools.task022 import io, score, statistics as st
from tools.task022.design import CLASSES, METHODS
from tools.task022_posthoc import recovery as r

def synthetic_rows(c):
    n,a=r.COUNTS[c]; blank=np.zeros((224,224),bool); fg=blank.copy();fg[30:60,30:60]=True
    rows=[r.mask_audit(0,blank,blank) for _ in range(n)]
    for j in range(a):
        union=fg.copy();source=fg.copy()
        if c=="ChocolateCookie" and j<2:
            extra=source[0:20,:].ravel();extra[:677]=True
        rows.append(r.mask_audit(1,source,union))
    return rows

class Recovery(unittest.TestCase):
    def test_expected_three_cases_and_other_classes_forbidden(self):
        for c in r.FAILED:self.assertEqual(r.audit_class(c,synthetic_rows(c)),r.expected_diagnostic(c))
        with self.assertRaises(ValueError):r.audit_class("CandyCane",synthetic_rows("GummyBear"))

    def test_no_extra_difference_or_incorrect_count(self):
        for c in r.FAILED:
            cases=[]
            for k in ("combined_only_foreground_pixels","component_union_only_foreground_pixels","union_mismatch_objects",
                      "normal_nonempty_combined_objects","normal_nonempty_union_objects","combined_empty_abnormal_objects",
                      "disagreed_abnormal_objects","disagreed_normal_objects"):
                rows=synthetic_rows(c);rows[0][k]+=1;cases.append(rows)
            rows=synthetic_rows(c);rows[0]["normal_objects"]-=1;rows[0]["abnormal_objects"]+=1;cases.append(rows)
            cases.append(synthetic_rows(c)[:-1]);rows=synthetic_rows(c);del rows[0]["normal_objects"];cases.append(rows)
            for rows in cases:
                with self.assertRaises(ValueError):r.audit_class(c,rows)

    def test_original_label_parity_and_byte_binding(self):
        with tempfile.TemporaryDirectory() as path:
            root=Path(path);c="GummyBear";sid="007";dst=root/c/"test_public"/"data";dst.mkdir(parents=True)
            a=np.zeros((512,512),np.uint8);a[0,0]=255;a[100:120,100:120]=255
            for name in ("bumps","dents","colors","normals"):Image.fromarray(a if name=="bumps" else a*0).save(dst/f"{sid}_{name}_mask.png")
            Image.fromarray(a).save(dst/f"{sid}_mask.png");(dst/f"{sid}_metadata.yaml").write_text("anomalous: true\n")
            hh={s:io.sha(dst/f"{sid}_{s}") for s in r.custody.SUFFIXES}
            old=score.label(root,c,sid,[512,512],hh)
            y,m,stats,qa=r.read_label(root,c,sid,[512,512],hh)
            self.assertEqual(y,old[0]);np.testing.assert_array_equal(m,old[1]);self.assertEqual(stats,old[2])
            self.assertEqual(qa["union_mismatch_objects"],0)
            b=a.copy();b[200:220,200:220]=255;Image.fromarray(b).save(dst/f"{sid}_mask.png")
            with self.assertRaises(ValueError):r.read_label(root,c,sid,[512,512],hh)
            hh["mask.png"]=io.sha(dst/f"{sid}_mask.png")
            with self.assertRaises(ValueError):score.label(root,c,sid,[512,512],hh)
            y,m,stats,qa=r.read_label(root,c,sid,[512,512],hh)
            want=np.asarray(Image.fromarray(b).resize((224,224),Image.Resampling.NEAREST))>0
            np.testing.assert_array_equal(m,want);self.assertEqual(qa["combined_only_foreground_pixels"],400)
            self.assertEqual(qa["component_union_only_foreground_pixels"],0)
            with self.assertRaises(ValueError):r.read_label(root,c,sid,[224,224],hh)
            (dst/f"{sid}_metadata.yaml").write_text("anomalous: not_boolean\n");hh["metadata.yaml"]=io.sha(dst/f"{sid}_metadata.yaml")
            with self.assertRaises(ValueError):r.read_label(root,c,sid,[512,512],hh)

    def test_bootstrap_actual_strata_exact_existing_child_streams(self):
        for c in r.FAILED:
            n,a=r.COUNTS[c];y=np.r_[np.zeros(n,int),np.ones(a,int)]
            # Use direct child spawning as independent check, not design.rng.
            subs=np.random.SeedSequence(420222).spawn(10)[CLASSES.index(c)].spawn(2)
            expected=np.zeros((10001,50),np.int32);expected[0]=1
            for v,k in enumerate((n,a)):
                ids=np.flatnonzero(y==v);z=np.random.Generator(np.random.PCG64(subs[v])).integers(k,size=(10000,k))
                for j in range(k):expected[1:,ids[j]]=(z==j).sum(axis=1)
            actual=st.bootstrap(c,y)
            np.testing.assert_array_equal(actual,expected)
            self.assertTrue((actual[:,y==0].sum(1)==n).all() and (actual[:,y==1].sum(1)==a).all())

    def test_scoring_arithmetic_body_ast_unchanged(self):
        def tail(fn):
            body=ast.parse(inspect.getsource(fn)).body[0].body
            ix=next(i for i,k in enumerate(body) if isinstance(k,ast.Assign) and isinstance(k.targets[0],ast.Name) and k.targets[0].id=="w")
            return ast.dump(ast.Module(body=body[ix:],type_ignores=[]))
        self.assertEqual(tail(score.score_class),tail(r.score_frozen_maps).replace("Attribute(value=Name(id='score', ctx=Load()), attr='readmaps', ctx=Load())","Name(id='readmaps', ctx=Load())"))

    def test_full_draw_mapping_and_independent_two_gates(self):
        g=np.random.default_rng(63);by={}
        for i,c in enumerate(CLASSES):
            v=g.uniform(.4,.6,size=10001);row={m:v.copy() for m in METHODS}
            row["C12"]+=g.uniform(.001,.006,size=10001);row["B24"]+=g.uniform(.002,.006,size=10001)
            row.update({k:np.ones(10001) for k in ("mse_C12","mse_R12","mse_B12","expected_C","expected_R")});by[c]=row
        with self.assertRaises(ValueError):st.summary({c:by[c] for c in r.GOOD})
        total=st.summary(by)["contrasts_pp"]
        for ref in ("B12","B24"):
            xx=np.stack([100*(by[c]["C12"]-by[c][ref]) for c in CLASSES]);delta=xx.mean(axis=0);n=int((xx[:,0]>0).sum())
            quant=np.quantile(delta[1:],[.025,.975,.0125,.9875],method="linear")
            result=total["C12-"+ref]
            np.testing.assert_allclose(result["ordinary95"],quant[:2],atol=1e-12)
            np.testing.assert_allclose(result["adjusted97_5"],quant[2:],atol=1e-12)
            self.assertAlmostEqual(result["point"],delta[0],places=12);self.assertEqual(result["positive_classes"],n)
            expected=(delta[0]>=.20 and quant[2]>0 and n>=7) if ref=="B12" else quant[2]>-.20
            self.assertEqual(result["gate"],"PASS" if expected else "DID_NOT_PASS")

    def test_scope_attempt_and_label_preflight_blocks_all_map_opens(self):
        # All files below are temporary dummy receipts, nothing from the actual dataset.
        import contextlib
        with tempfile.TemporaryDirectory() as path,contextlib.ExitStack() as stack:
            job=Path(path);state=job/"state";root=job/"dataset";root.mkdir();state.mkdir();pr=state/"public-prediction";pr.mkdir()
            seals={}
            for c in CLASSES:
                d=pr/c;d.mkdir();io.write(d/"seal.json",dict(category=c));seals[c]=io.sha(d/"seal.json")
            io.write(pr/"complete.json",dict(seals=seals,code=r.PREDICTION_CODE,normal="nh"))
            io.write(state/"label-custody.json",{})
            lp=job/"lock.json"
            lock=dict(source_limitations="toy",version="toy",old_files_sha256={"state/score/"+c+"-failed.json":"toy-hash" for c in r.FAILED});lock["old_files_sha256"]["state/public-prediction/complete.json"]=io.sha(pr/"complete.json");io.write(lp,lock)
            normal=dict(dataset_path_digest="fake-root",release_digest=r.RELEASE,public_test_exposure="known")
            receipt=dict(state_id="fake-state",normal_sha256="nh")
            out={};draw={}
            for c in r.GOOD:
                out[c]=dict(cohort=dict(normal=25,abnormal=25));draw[c]={}
            stack.enter_context(patch.dict(os.environ,{"CUDA_VISIBLE_DEVICES":""}))
            stack.enter_context(patch.object(r,"LOCK",lp))
            stack.enter_context(patch.object(r,"gate_code",return_value="toy-approved"))
            stack.enter_context(patch.object(r,"snapshot_lock",return_value=lock))
            stack.enter_context(patch.object(io,"normal_guard",return_value=(normal,receipt)))
            stack.enter_context(patch.object(io,"state_id",side_effect=lambda p:"fake-root" if p==root else "fake-state"))
            stack.enter_context(patch.object(r,"load_old",return_value=(out,draw)))
            stack.enter_context(patch.object(r,"verify_class",return_value={}))
            stack.enter_context(patch.object(r.custody,"label_guard",return_value={"classes":{c:{} for c in CLASSES}}))
            labels=stack.enter_context(patch.object(r,"label_preflight",side_effect=ValueError("synthetic extra deviation")))
            maps=stack.enter_context(patch.object(r,"score_frozen_maps",side_effect=AssertionError("must never open maps")))
            stack.enter_context(patch.object(score,"publishable_rows",return_value={}))
            args=["--job",str(job),"--approved-commit","toy"]
            r.main(args)
            self.assertEqual(labels.call_count,3);maps.assert_not_called()
            report=io.read(state/"score-posthoc-1"/"summary.json")
            self.assertEqual(report["status"],"PARTIAL");self.assertEqual(set(report["failures"]),set(r.FAILED));self.assertIsNone(report["main"])
            with self.assertRaisesRegex(ValueError,"already exists"):r.main(args)
            self.assertEqual(labels.call_count,3);maps.assert_not_called()
if __name__=="__main__":unittest.main()
