"""Synthetic, label-free, CPU-only TASK-025C design/selected-read/kernel tests."""
import copy
import unittest
import numpy as np
from tools.task025c import method as m


def fit(L,group=0):
    lamps=m.lamp_groups(L)[group]
    # grid data has deterministic pair-identical interactions, known matching.
    a=np.zeros((10,L,4,63,63),np.float32)
    for i in range(L):a[:,i,[0,3]]=(i//2)*2
    return m.fit_design(a,lamps,0,group_index=group)


def gridpack(d,seed=91):
    rng=np.random.default_rng(seed)
    return {(l,p):rng.random(m.spec(p),dtype=np.float32)
            for l in d["lamps"] for p in m.PHASES}


class Methods(unittest.TestCase):
    def test_groups_and_budgets(self):
        for L,count,groups in [(4,3,3),(6,15,2),(8,105,3),(12,10395,1)]:
            self.assertEqual(len(m.lamp_groups(L)),groups)
            for g in range(groups):
                d=fit(L,g)
                self.assertEqual(d["matching_count"],count)
                self.assertEqual(d["pairs"],tuple(zip(d["lamps"][::2],d["lamps"][1::2])))
                self.assertEqual(d["Q_C"],0)
                self.assertEqual(d["Q_ratio"],0)
                self.assertEqual([len(d["selected"][k]) for k in m.METHODS[:-1]],
                                 [L,2*L,2*L,2*L,4*L])

    def test_tie_constant_and_zero_denominator(self):
        lamps=m.lamp_groups(12)[0]
        d=m.fit_design(np.zeros((10,12,4,63,63)),lamps,0)
        self.assertEqual(d["ties"],10395)
        self.assertIsNone(d["Q_ratio"])
        self.assertEqual(d["pairs"],tuple(zip(lamps[::2],lamps[1::2])))

    def test_selected_input_only_and_unselected_perturbation(self):
        for L in (4,6,8,12):
            d=fit(L);a=gridpack(d)
            for method in ("C","R"):
                keys=set(d["selected"][method])
                class Guard:
                    def __init__(self):self.used=set()
                    def __getitem__(self,k):
                        if k not in keys or k in self.used:raise AssertionError("unexpected source read")
                        self.used.add(k);return a[k]
                source=Guard();z,p=m.selected_map(source,d,method)
                self.assertEqual(source.used,keys)
                b={k:a[k] if k in keys else np.full_like(a[k],np.nan) for k in a}
                np.testing.assert_array_equal(z,m.selected_map(b,d,method)[0])
                with self.assertRaises(KeyError):
                    m.selected_map({k:v for k,v in a.items() if k!=next(iter(keys))},d,method)

    def test_reject_wrong_identity_order_sign(self):
        d=fit(6);a=gridpack(d);l,p=d["selected"]["C"][0]
        a[l,p]=m.Native(1,0,l,p,a[l,p]) # wrong class
        with self.assertRaisesRegex(ValueError,"misbound"):
            m.selected_map(a,d,"C")
        a=gridpack(d);d=copy.deepcopy(d)
        d["selected"]["C"]=tuple(reversed(d["selected"]["C"]))
        with self.assertRaisesRegex(ValueError,"unsorted"):
            m.selected_map(a,d,"C")

    def test_alignment_boundary_readout_and_P(self):
        d=fit(6)
        a={(l,p):np.ones(m.spec(p),np.float32) for l in d["lamps"] for p in m.PHASES}
        maps,diag=m.predict_maps(a,d)
        for s in maps.values():np.testing.assert_allclose(s,1,rtol=0,atol=1e-7)
        for k,v in diag.items():self.assertAlmostEqual(v,0,places=10)
        a=gridpack(d);maps,diag=m.predict_maps(a,d)
        np.testing.assert_array_equal(np.sort(maps["A"],axis=None),np.sort(maps["P"],axis=None))
        self.assertLessEqual(diag["full_node_max"],2e-6)

    def test_orientation_flip_math(self):
        d=fit(6);a=gridpack(d);b=copy.deepcopy(d)
        swap=dict(O="H",D="V",H="O",V="D")
        b["selected"]["C"]=m._sort((l,swap[p]) for l,p in d["selected"]["C"])
        c=m.selected_map(a,d,"C")[0];f=m.selected_map(a,b,"C")[0]
        full=m.selected_map(a,d,"Full")[0]
        np.testing.assert_allclose((c+f)/2,full,rtol=0,atol=2e-7)

    def test_group_gamma_and_cache_direct(self):
        rng=np.random.default_rng(13)
        b=rng.normal(size=(10,6,3,3,384)).astype(np.float16)
        lamps=m.lamp_groups(6)[0]; sub=lamps[:4]
        samples=m.gamma_samples(b,device="cpu",lamps=lamps)
        g=m.group_gamma(samples,sub)
        g2=m.group_gamma(m.gamma_samples(b[:,:4],device="cpu",lamps=sub),sub)
        self.assertEqual(g,g2)
        ids=list(range(10))
        cached=m.distances(b[:,:4],b[:,:4],g,ids,ids,fit=True,device="cpu")
        direct=m.distances(b[:,:4],b[:,:4],g2,ids,ids,fit=True,device="cpu")
        np.testing.assert_array_equal(cached,direct)
        with self.assertRaisesRegex(ValueError,"role leakage"):
            m.distances(b[:1,:4],b[:,:4],g,ids[:1],ids,device="cpu")

    def test_calibration(self):
        c={k:np.broadcast_to(np.arange(1,7,dtype=float)[:,None,None],(6,224,224))
           for k in m.METHODS[:-1]}
        self.assertEqual(m.calibration_cuts(c),dict.fromkeys(m.METHODS,6.0))
        c["C"]=np.zeros((6,224,224))
        with self.assertRaisesRegex(ValueError,"nonpositive"):m.calibration_cuts(c)


if __name__=="__main__":unittest.main()
