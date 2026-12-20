import unittest
import numpy as np

from tools.attribution.phase_stats import (
    bootstrap_views, category_flag, decide, development, interval,
    macro_ratio, main_intervals, paired_risk,
)


class PhaseStatsTest(unittest.TestCase):
    def test_development_exact_boundaries(self):
        self.assertEqual(development(1395, 1269, .10, 5), "PASS")
        self.assertEqual(development(1396, 1269, .10, 5), "STOP_DEV_FRAGMENTATION")
        self.assertEqual(development(1395, 1269, .100001, 5), "STOP_DEV_RISK")
        self.assertEqual(development(1395, 1269, .10, 5.000001), "STOP_DEV_RISK")
        self.assertEqual(development(1395, 1269, float("nan"), 5), "INCONCLUSIVE")

    def test_all_main_gates(self):
        baseline = dict(CB=(.20,.01,.40),CB40=(0,-.19,.1),CP=(0,-.19,.1),
                        ER=(.7,.6,.9),EHV=(.7,.6,.9),MB=(.7,.6,.9))
        guard = dict(domains_c=110,domains_p=100,pixel_hi=.10,object_hi=5,
                     recall_lo=-1,tiny_lo=-1,aupro30_lo=-1,aupro05_lo=-1,
                     near_fpr_delta=0)
        self.assertEqual(decide(baseline,7,[.1]*10,guard),"GO_PHASE_EFFICIENCY_EXPLORATORY")
        for key,row,status in (
            ("CB", (.2,0,.4), "STOP_PHASE_AP"),
            ("CB40", (0,-.20,.1), "INCONCLUSIVE_PHASE_NONINFERIORITY"),
            ("CP", (0,-.20,.1), "INCONCLUSIVE_PHASE_NONINFERIORITY"),
            ("ER", (.7,.6,1), "INCONCLUSIVE_LAMP_PAIRING"),
            ("EHV", (.7,.6,1), "INCONCLUSIVE_PHASE_GEOMETRY"),
            ("MB", (.7,.6,1), "INCONCLUSIVE_REALIZED_ERROR"),
            ("MB", (.7,None,None), "INCONCLUSIVE"),
        ):
            with self.subTest(key=key):
                self.assertEqual(decide(baseline | {key:row},7,[.1]*10,guard),status)
        self.assertEqual(decide(baseline,7,[.09]*10,guard | {"near_fpr_delta":.01}),
                         "LIMITED_SINGLE_CATEGORY")
        self.assertEqual(category_flag(.2,[.09]*10), "LIMITED_SINGLE_CATEGORY")
        self.assertIsNone(category_flag(.2,[.1]*10))

    def test_bootstrap_reproducible_and_undefined(self):
        lab = [[0,1,0]]*10
        w = bootstrap_views([3]*10, labels=lab, draws=8)
        for wi in w:
            np.testing.assert_equal(wi[:,1],1)
            np.testing.assert_equal(wi[:,0]+wi[:,2],2)
        np.testing.assert_equal(w[0], bootstrap_views([3]*10, labels=lab, draws=8)[0])
        np.testing.assert_equal(paired_risk([[[3,1]]*3]*10, [[[2,0]]*3]*10,w),1)
        self.assertEqual(interval([.5,np.nan,2]),(.5,None,None))
        np.testing.assert_equal(macro_ratio([[1.]*3]*10, [[0.]*3]*10,w), np.nan)
        np.testing.assert_allclose(interval([9,0,1], adjusted=True),(9,1/240,239/240))
        a = dict(C20=[2,2],B=[1,1],B40=[1,1],P=[1,1])
        c = main_intervals(a,ec=[1,1],er=[2,0],ehv=[2,2],mc=[1,1],mb=[2,2])
        self.assertEqual(c["ER"]["adjusted"],(.5,None,None))


if __name__ == "__main__":
    unittest.main()
