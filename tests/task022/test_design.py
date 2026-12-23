import ast,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from tools.task022 import design as d,geometry as geo,inference
class Design(unittest.TestCase):
    def setUp(self):
        self.r=np.random.default_rng(42)
        self.a=self.r.normal(size=(4,6,4,5,6)); self.w=d.w_effect(self.a); self.ds=d.paircost(self.w)
        self.des=d.make(d.CLASSES[0],self.ds)
        self.raw={(i,p):self.r.random((32-int(p in ("V","D")),32-int(p in ("H","D"))),dtype=np.float32) for i,p in d.ALL}
    def test_exact_families(self):
        self.assertEqual(len(d.matchings(d.LAMPS)),15);self.assertEqual(len(set(d.balanced())),20)
        self.assertEqual(len(set(d.paired(self.des["pairs"]))),8)
        self.assertEqual(len(d.allocations(self.des)),33)
    def test_every_design_identity(self):
        direct=self.a.mean(axis=(1,2))
        for pos in d.balanced():
            selected=np.mean([self.a[:,i-1,d.PHASES.index(p)] for i,p in d.cut(pos)],axis=0)
            s=np.array([1 if i in pos else -1 for i in d.LAMPS])
            delta=(self.w*s[None,:,None,None]).sum(1)/6
            np.testing.assert_allclose(selected-direct,delta,atol=2e-15,rtol=0)
            self.assertAlmostEqual(d.q(self.ds,pos),np.mean(delta**2),places=13)
    def test_two_expected_Qs(self):
        p=self.des["pairs"];self.assertAlmostEqual(np.mean([d.q(self.ds,s) for s in d.paired(p)]),self.des["expected_C"],places=14)
        self.assertAlmostEqual(np.mean([d.q(self.ds,s) for s in d.balanced()]),self.des["expected_R"],places=14)
    def test_flip(self):
        for s in d.balanced():self.assertEqual(d.q(self.ds,s),d.q(self.ds,tuple(i for i in d.LAMPS if i not in s)))
    def test_ties_constant_single_lamp(self):
        z=np.ones_like(self.a);cost=d.paircost(d.w_effect(z));ds=d.make(d.CLASSES[0],cost)
        self.assertEqual(ds["ties"],15);self.assertEqual(ds["pairs"],((1,2),(3,4),(5,6)))
        z[:,1,0]=2;self.assertTrue(all(abs(d.q(d.paircost(d.w_effect(z)),p)-(1/24)**2)<1e-14 for p in d.balanced()))
    def test_bad_values_and_shape(self):
        self.a[0,0,0,0,0]=np.inf
        with self.assertRaises(ValueError):d.w_effect(self.a)
        with self.assertRaises(ValueError):d.w_effect(np.ones((4,4,6,2,2)))
        self.ds[(1,2)]=np.nan
        with self.assertRaises(ValueError):d.make(d.CLASSES[0],self.ds)
    def test_query_sets_and_count(self):
        a=d.allocations(self.des)
        for k,keys in a.items():
            self.assertEqual(len(keys),d.BUDGET.get(k,12))
            if k not in ("A6","B12","B24"): self.assertTrue(all(sum(p==h for _,p in keys)==3 for h in d.PHASES))
        self.assertEqual([sum(p==h for _,p in a["B12"]) for h in d.PHASES],[6,2,2,2])
    def test_deploy_bounded(self):
        keys=d.cut((1,2,3)); requested=[]
        class Gate:
            def __getitem__(_,k):
                if k not in keys:raise AssertionError(k)
                requested.append(k);return self.raw[k]
            def __iter__(_):raise AssertionError("all raw slices were enumerated")
        num=d.readout(d.selected(Gate(),keys),keys,"C12")
        self.assertEqual(tuple(requested),keys)
        np.testing.assert_array_equal(num,(np.stack([d.align(self.raw[k],k[1]) for k in keys]).mean(0)).astype(np.float32))
    def test_nonfinite_selected_wrong_order(self):
        keys=d.cut((1,2,3))
        with self.assertRaises(ValueError):d.readout(d.selected(self.raw,keys),tuple(reversed(keys)),"C12")
        self.raw[keys[0]][0,0]=np.nan
        with self.assertRaises(ValueError):d.selected(self.raw,keys)
    def test_014_rounding_reference(self):
        # Evaluate the *pinned dependency's own definitions*, independent of our reimplementation.
        base=Path(__file__).resolve().parents[2]/"tools/attribution"
        def extract(path,names,extra=None):
            tree=ast.parse((base/path).read_text()); f=[x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name in names]
            ns={"np":np,**(extra or {})};exec(compile(ast.Module(f,type_ignores=[]),path,"exec"),ns);return ns
        hist=extract("miispr_math.py",{"lift","interpolate"})
        q=self.raw[1,"O"]
        np.testing.assert_array_equal(geo.lift(q),hist["lift"](q))
        keys=d.allocations(self.des)
        for m in ("B12","B24"):
            kk=keys[m];n=len(kk);expected=hist["lift"](q).astype(float)*(6/n)
            for p,(dx,dy) in zip(d.PHASES[1:],geo.PHASES[1:]):
                summed=np.stack([self.raw[k] for k in kk if k[1]==p]).astype(float).sum(0)
                expected+=hist["interpolate"](summed,(np.arange(63)-dx)/2,(np.arange(63)-dy)/2)/n
            np.testing.assert_array_equal(d.readout(d.selected(self.raw,kk),kk,m,q),expected.astype(np.float32))
        self.assertEqual(d.f24(self.raw).dtype,np.float64)
    def test_transfer_ties(self):
        a=np.array([[4.,4.,2.,3.,1.]]);b=np.array([[0.,0.,1.,0.,1.]])
        for cut in np.unique(a):self.assertEqual((a>cut).sum(),(geo.transfer(a,b)>cut).sum())
        np.testing.assert_array_equal(geo.transfer(a,b),[[2,3,4,1,4]])
    def test_independent_rng_selection(self):
        a=d.split(d.CLASSES[0],range(1000),range(100));b=d.split(d.CLASSES[0],range(999,-1,-1),range(99,-1,-1))
        self.assertEqual(a,b);self.assertEqual(len(set(a["reference"])),18)
        self.assertEqual(len(set(a["calibration"])|set(a["development"])),100)
        self.assertNotEqual(a,d.split(d.CLASSES[1],range(1000),range(100)))
        with self.assertRaises(ValueError):d.split(d.CLASSES[0],range(999),range(100))
        self.assertNotEqual(d.rng(420221,d.CLASSES[0],0).random(),d.rng(420221,d.CLASSES[0],1).random())
