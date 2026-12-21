import unittest
from tools.attribution.phase_stats import decision_details, retained_gain, audit_small_tables, verify_small_table_claims

MAIN = dict(CB=(.21,.1,.3), CB40=(.2,-.1,.3), CP=(.49,.1,.6),
            ER=(.8,.7,.9), EHV=(.8,.7,.9), MB=(.8,.7,.9))
GUARD = dict(domains_c=110, domains_p=100,pixel_hi=.1,object_hi=5,
             recall_lo=-1,tiny_lo=-1,aupro30_lo=-1,aupro05_lo=-1,near_fpr_delta=0)


class RevisedStats(unittest.TestCase):
    def test_precedence(self):
        self.assertEqual(decision_details(MAIN,7,[.03]+[.23]*9,GUARD)["verdict"],
                         "LIMITED_SINGLE_CATEGORY")
        small = MAIN | {"CB": (.19,.1,.3)}
        self.assertEqual(decision_details(small,7,[.03]+[.23]*9,
                                         GUARD | {"tiny_lo":None})["verdict"], "INCONCLUSIVE")
        self.assertEqual(decision_details(small,7,[.03]+[.23]*9,GUARD)["verdict"], "STOP_PHASE_AP")
        mixed = MAIN | {"ER": (.9,.8,1), "CB40": (0,-.2,.1)}
        self.assertEqual(decision_details(mixed,7,[.105]*10,GUARD)["verdict"],
                         "INCONCLUSIVE_PHASE_NONINFERIORITY")

    def test_promotion_separate(self):
        a = decision_details(MAIN,7,[.105]*10,GUARD,7)
        self.assertEqual(a["verdict"], "GO_PHASE_EFFICIENCY_EXPLORATORY")
        self.assertFalse(a["promotion_eligible"])
        b = decision_details(MAIN | {"CP": (.50,.1,.6)},7,[.105]*10,GUARD,7)
        self.assertTrue(b["promotion_eligible"])
        self.assertFalse(b["baseline_replaced"])
        self.assertIsNone(retained_gain(15, 14, 14))
        self.assertEqual(retained_gain(15, 16, 14), .5)

    def test_weighted_audit_and_tamper(self):
        a = dict(c_pixels=1,p_pixels=0,total_pixels=10,c_domains=1,p_domains=0,
                 ec=1,er=2,eh=2,ev=2,mc=1,mb=3)
        b = a | {"c_pixels":0, "c_domains":0,"er":0}
        rows = [[a,b] for _ in range(10)]
        w = [[[1,1],[2,0],[0,2]] for _ in range(10)]
        result = audit_small_tables(rows,w)
        self.assertEqual(result["pixel"]["ordinary"][0],5)
        self.assertEqual(result["ER"]["adjusted"],(1,None,None))
        self.assertEqual(verify_small_table_claims(rows,w,result),result)
        with self.assertRaisesRegex(ValueError,"audit.domains_c"):
            verify_small_table_claims(rows,w,result | {"domains_c":99})
        w[0][1] = [3,0]
        with self.assertRaisesRegex(ValueError,"weight sum"):
            audit_small_tables(rows,w)


if __name__ == "__main__":
    unittest.main()
