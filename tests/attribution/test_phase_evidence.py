"""Synthetic assertions only. No real accelerator or release is attested here."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from tools.attribution import phase_evidence as ev, phase_audit as audit, phase_stats as ps, phase_run as run


def simulated():
    m=json.loads((ev.PREVIOUS/"metrics.json").read_text())
    m.update(status=ev.PASS, versions=dict(ev.PIN,cuda="12.1"),free_before=32*ev.GIB,
             free_after=32*ev.GIB,peak_cuda_allocated_bytes=4096,peak_synthetic_output_bytes=64)
    for a in m["cases"]:
        pos,neg=[[0]*52 for _ in range(2)],[[0]*52 for _ in range(2)]
        pos[1][49]=1
        neg[0][48]=1
        a["revision"]=dict(status="PASS", device=a["device"], boxes=50,score_dtype="float32",
            mask_dtype="numpy.uint8" if a["device"]=="cpu" else "torch.uint8",dtype="numpy.float64" if a["device"]=="cpu" else "torch.float32",
            torch="2.2.2",adeval="1.1.0",official_30_finite=True,official_30=1.,
            prediction_seal="b"*64,seal_after="b"*64,draw_count=2,positive=pos,negative=neg,
            official_30_abs_difference=0.,draws={"0.3":[1.,1.],"0.05":[1.,1.]})
        for t in ("0.3","0.05"):
            a["revision"][t]=dict(actual=1.,reference=1.,abs_difference=0.,zero=False,defined=True)
    v=dict(command_exit=[0]*4,commands=["fixture"]*4,synthetic_exit=0,metrics_exit=0,
           elapsed_seconds=1,free_before=32*ev.GIB,free_after=32*ev.GIB,peak_child_rss_bytes=4096,output_bytes=10)
    return m,v


class Matrix(unittest.TestCase):
    def test_unavailable_with_consistent_hashes_cannot_pass(self):
        m=json.loads((ev.PREVIOUS/"metrics.json").read_text())
        v=json.loads((ev.PREVIOUS/"validation.json").read_text())
        self.assertEqual(ev.derive(m),ev.RESOURCE)
        m["status"]=ev.PASS
        v["metrics_exit"]=0
        with self.assertRaisesRegex(ValueError,"matrix verdict"):
            ev.validate(m,v)
        m.update(free_before=32*ev.GIB,free_after=32*ev.GIB)
        self.assertEqual(ev.derive(m),ev.ASSET)

    def test_all_revised_required(self):
        m,v=simulated()
        self.assertEqual(ev.validate(m,v),ev.PASS)
        for state in ("FAIL","UNAVAILABLE","UNVERIFIED_VERSION"):
            x=copy.deepcopy(m)
            x["cases"][1]["revision"].update(status=state,reason="fixture")
            with self.subTest(state=state),self.assertRaisesRegex(ValueError,"matrix verdict"):
                ev.validate(x,v)
        for tail in ([],[m["cases"][0]]):
            with self.assertRaisesRegex(ValueError,"unique"):
                ev.validate(m|{"cases":m["cases"][:-1]+tail},v)

    def test_no_claim_from_incomplete_evidence(self):
        m,v=simulated()
        for update in ({"versions":dict(m["versions"],adeval="wrong")},{"free_after":29*ev.GIB},
                       {"peak_cuda_allocated_bytes":None},{"elapsed_seconds":14401}):
            with self.subTest(update=update),self.assertRaises(ValueError):
                ev.validate(m|update,v)
        for update in ({"official_30":float("nan")},{"official_30_finite":False},{"device":"cuda"},
                       {"seal_after":"z"*64},{"draw_count":0},{"dtype":"torch.float32"}):
            x=copy.deepcopy(m)
            x["cases"][0]["revision"].update(update)
            with self.subTest(update=update),self.assertRaises(ValueError):
                ev.validate(x,v)
        for exits in ([0,0,0,1],[0,1,0,0]):
            with self.assertRaisesRegex(ValueError,"command exits"):
                ev.validate(m,v|{"command_exit":exits})
        m["cases"][0]["revision"]["draws"]["0.05"][1]=0.
        with self.assertRaisesRegex(ValueError,"resampled"):
            ev.validate(m,v)


class Stage(unittest.TestCase):
    def test_contradictory_dev_counts_and_stop(self):
        with tempfile.TemporaryDirectory(prefix="virtual-audit-") as td:
            q=Path(td)
            run.write(q/"virtual-config.json",dict(head="fixture",bindings={}))
            def seal(stage,verdict,**files):
                files["exit.json"]=dict(verdict=verdict,stage=stage,exit=0)
                outputs={}
                for k,v in files.items():
                    p=q/(stage+"-"+k)
                    run.write(p,v)
                    outputs[p.name]=audit.sha(p)
                doc=dict(stage=stage,verdict=verdict,virtual=True,head="fixture",
                         anchor="fixture",config={},outputs=outputs)
                run.write(q/(stage+"-seal.json"),doc)
                return doc
            for stage in ("fit","calibration"):
                seal(stage,"PASS")
            rows=[[dict(c_pixels=4,p_pixels=2,total_pixels=602112,c_domains=2,p_domains=1,
                        category=c,identity=c,ec=1,er=2,eh=2,ev=2,mc=1,mb=3)] for c in audit.CLASSES]
            weights=[[[1],[1]] for c in rows]
            sm=ps.audit_small_tables(rows,weights)
            self.assertEqual(sm["development"],"STOP_DEV_FRAGMENTATION")
            small=dict(rows=rows,labels=None,weights=weights,summary=sm)
            risk=dict(domains_c=10,domains_p=10,pixel=sm["pixel"]["ordinary"],object=sm["object"]["ordinary"])
            def prepare(verdict):
                return seal("development",verdict,**{"small-tables.json":small,"risk.json":risk})
            doc=prepare("PASS")
            with self.assertRaisesRegex(ValueError,"development domains_c"):
                audit.verify_stage(q,"development",doc)
            with patch.object(run,"virtual_targets",side_effect=AssertionError("early labels")):
                with self.assertRaisesRegex(run.Block,"development domains_c"):
                    run.run("test",None,None,q,True)
            self.assertFalse((q/"test").exists())
            risk["domains_c"]=20
            doc=prepare(sm["development"])
            for key,values in (
                ("objects",[dict(category=c,method=k,identity=c,K=n*2,domains=n)
                            for c in audit.CLASSES for k,n in (("C20",2),("P",1))]),
                ("errors",[dict(category=c,index=0,view=j,E_C=1,E_R=2,E_H=2,E_V=2,M_C=1,M_B=3)
                           for c in audit.CLASSES for j in range(12)])):
                p=q/("development-"+key+".csv")
                run.table(p,values)
                doc["outputs"][p.name]=audit.sha(p)
            run.write(q/"development-seal.json",doc)
            audit.verify_stage(q,"development",doc)
            with self.assertRaisesRegex(run.Block,"predecessor"):
                run.gate("test",q,True)
