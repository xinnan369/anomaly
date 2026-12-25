"""Guardrails for denominators, missingness, post-hoc masks, independent checks and costs."""
import copy, csv, hashlib, math, unittest
from audit_baselines import BASE, SCOPES, CATS, ALL_METHODS, inputs, audit, outputs

class CommonSupport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.t,cls.sources=inputs()
    def test_denominators_and_primary_points(self):
        p,_,_,s,_,q=audit(self.t)
        cases={"ALL10":(10,699,200,499,8388),"COMMON9_EX_DOLL":(9,629,180,449,7548),"DOLL_ONLY_DIAGNOSTIC":(1,70,20,50,840)}
        for lab,expected in cases.items():
            for r in s:
                if r[0]==lab:self.assertEqual((r[1],*r[3:7]),expected)
        for scope,m,num in (("ALL10","INP-Former",8.926535947962176),("COMMON9_EX_DOLL","INP-Former",6.752826930836319),("COMMON9_EX_DOLL","Dinomaly original",5.493210627773900),("DOLL_ONLY_DIAGNOSTIC","Dinomaly stabilized",23.52040462042993),("ALL10","ViT-B/P",15.765685509440890),("COMMON9_EX_DOLL","ViT-B/P",15.181282648250848),("ALL10","ViT-S/C20",14.632970849282083)):
            self.assertAlmostEqual(q[scope,m][0],num,places=10)
        self.assertGreater(p["Doll","INP-Former"][0],p["Doll","ViT-B/P"][0]);self.assertGreater(p["Doll","Dinomaly stabilized"][0],p["Doll","ViT-B/P"][0])
    def test_matrix_is_exhaustive_and_na_not_zero(self):
        p,stat,rows,sums,x,q=audit(self.t);self.assertEqual(len(p),170);self.assertEqual(len(q),51)
        for m,n in (("INP-Former",10),("Dinomaly original",9),("Dinomaly stabilized",1),("PatchCore",0),("AnomalyDINO",0)):
            self.assertEqual(sum(p[c,m] is not None for c in CATS),n)
        self.assertEqual(stat["Doll","Dinomaly original"],"NA_FAILED_ORIGINAL")
        self.assertIsNone(q["ALL10","Dinomaly original"]);self.assertIsNone(q["ALL10","Dinomaly stabilized"])
        for m in ("PatchCore","AnomalyDINO"):
            for scope in SCOPES:self.assertIsNone(q[scope,m])
        self.assertNotIn("M2AD",ALL_METHODS);self.assertTrue(all("mixed" not in x.lower() for x in ALL_METHODS))
    def test_reconciliation_is_numeric_not_a_copy(self):
        _,_,_,_,rows,_=audit(self.t);self.assertEqual(len(rows),58)
        self.assertLess(max(abs(float(r[-1])) for r in rows),2e-10)
        mutated=copy.deepcopy(self.t);mutated["published"][0]["pixel_AP_pct"]="0.2"
        with self.assertRaisesRegex(ValueError,"published numeric mismatch"):audit(mutated)
    def test_duplicate_and_doll_failure_fail_closed(self):
        t=copy.deepcopy(self.t);t["vitb19"].append(t["vitb19"][0])
        with self.assertRaisesRegex(ValueError,"duplicate"):audit(t)
        t=copy.deepcopy(self.t)
        next(r for r in t["p2-history"] if r["category"]=="Doll" and r["reference"]=="Dinomaly")["Pixel_AP"]="0.2"
        with self.assertRaisesRegex(ValueError,"Doll failure leaked"):audit(t)
    def test_no_nearest_neighbor_leakage_and_support_alignment(self):
        base=outputs(self.t)
        changed=copy.deepcopy(self.t)
        for r in changed["vits23a"]:
            if r["mask"]=="N":r["AP"]="0.999"
        self.assertEqual(base,outputs(changed))
        next(r for r in changed["pop"] if r["mask"]=="H")["positive"]="999"
        with self.assertRaisesRegex(ValueError,"H support mismatch"):audit(changed)
    def test_training_and_cost_denominators(self):
        for m,n in (("INP-Former",10),("Dinomaly",9)):
            r=[x for x in self.t["historiccost"] if x["method"]==m]
            self.assertEqual(len(r),n);self.assertTrue(all(x["epochs"]=="100" for x in r))
            self.assertTrue(all(int(x["iterations"])==(29000 if x["category"]=="Dice" else 30000) for x in r))
            self.assertTrue(all(x["status"]=="HISTORICAL_DIFFERENT_PROTOCOL_NOT_021" for x in r))
        with (BASE/"future-cost.csv").open(encoding="utf-8") as fp:r=list(csv.DictReader(fp))
        self.assertEqual(len(r),2)
        for x in r:
            self.assertEqual(int(x["lamp_view_banks"]),10*12*10)
            self.assertEqual(int(x["reference_source_frames_before_augmentation"]),10*12*10*int(x["reference_objects_per_category"]))
            self.assertEqual(int(x["source_query_frames"]),699*12*10)
            self.assertEqual(int(x["fused_views"]),699*12)
            self.assertEqual(int(x["fp32_fused_map_bytes_conditional"]),699*12*224*224*4)
            self.assertEqual(x["measured_walltime"],"NA")
    def test_no_reference_filling_or_mixed_source(self):
        # A published mixed scenario exists but cannot be reported as an original result.
        old=copy.deepcopy(self.t);mixed=next(x for x in old["published"] if x["scope"].startswith("all10_mixed"))
        out=outputs(old);mixed["pixel_AP_pct"]="88.888"
        self.assertEqual(out,outputs(old))
if __name__=="__main__":unittest.main()
