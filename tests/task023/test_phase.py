import importlib.util
import unittest
from unittest.mock import patch
import numpy as np
from tools.attribution import phase_math as pm
from tools.task023 import engine as e, phase as p
from tools.task023.common import historical_groups,CL,PHASES


class Traced(dict):
    def __init__(self,x,allowed):
        super().__init__(x);self.allowed=set(allowed);self.seen=[]
    def __getitem__(self,k):
        if k not in self.allowed or k in self.seen: raise AssertionError('unselected/repeated access')
        self.seen.append(k);return dict.__getitem__(self,k)


class Geometry(unittest.TestCase):
    def setUp(self):
        rr=np.random.default_rng(42)
        self.arr={};self.c='Bird';self.j=0
        for lamp in pm.LAMPS:
            for ph in PHASES:
                y=rr.uniform(0,1,size=e.spec(ph)).astype('f')
                self.arr[lamp,ph]=p.Native('Bird',0,lamp,ph,y)
        self.anchor=np.stack([self.arr[l,'O'].grid for l in pm.LAMPS]).mean(0)
        self.groups=historical_groups(self.c,self.j)
        self.par=p.make_design(rr.normal(size=(18,10,4,3,7)),0,0)

    def test_sizes_and_selected_only(self):
        self.assertEqual(len(pm.matchings()),945)
        self.assertEqual(list(map(len,self.groups.values())),[3,3,4])
        self.assertEqual(self.par['fit_orientation']['C32']['n'],32)
        self.assertEqual(self.par['fit_orientation']['R252']['n'],252)
        self.assertLessEqual(self.par['fit_orientation']['C32']['mean'],self.par['fit_orientation']['R252']['mean'])
        for m,num in [('A',10),('B',20),('C20',20),('R20',20),('B40',40)]:
            if m in ('C20','R20'): use=self.par['selected' if m=='C20' else 'random_selected']
            else: use=[(l,'O') for l in pm.LAMPS]+([] if m=='A' else
                 [(l,ph) for ph in PHASES[1:] for l in (self.groups[ph] if m=='B' else pm.LAMPS)])
            store=Traced(self.arr,use)
            z=p.native(m,store,'Bird',0,self.groups,self.par,self.anchor)
            self.assertEqual(len(store.seen),num)
            expected=sum(pm.align(self.arr[l,ph].grid,ph) for l,ph in use)/num
            if m=='A': expected=expected[::2,::2]
            np.testing.assert_allclose(z,expected,atol=2e-7,rtol=0)

    def test_tag_swaps_wrong_key_missing_dupes(self):
        pick=self.par['selected'];l,ph=pick[0]
        for tag in [p.Native('Car',0,l,ph,self.arr[l,ph].grid),p.Native('Bird',1,l,ph,self.arr[l,ph].grid),
                    p.Native('Bird',0,(l%10)+1,ph,self.arr[l,ph].grid),p.Native('Bird',0,l,'Z',self.arr[l,ph].grid)]:
            bad=dict(self.arr);bad[l,ph]=tag
            with self.assertRaises(ValueError):p.native('C20',bad,'Bird',0,self.groups,self.par,self.anchor)
        bad=dict(self.arr);del bad[l,ph]
        with self.assertRaises(KeyError):p.native('C20',bad,'Bird',0,self.groups,self.par,self.anchor)
        with self.assertRaises(ValueError):p.Access(self.arr,[(l,ph)]*2,'Bird',0)
        g=dict(self.groups);g['D']=g['D'][:-1]
        with self.assertRaises(ValueError):p.native('B',self.arr,'Bird',0,g,self.par,self.anchor)
        with self.assertRaises(ValueError):p.native('A',self.arr,'Bird',0,self.groups,self.par,self.anchor+0.001)

    def test_distance_leakage_and_automatic_frozen_directions(self):
        a=np.arange(18*10*4*2).reshape(18,10,2,2,2).astype('e')
        ids=[f'fit{x}' for x in range(18)]
        e.validate_match(a,a,.012,ids,ids,True)
        e.validate_match(a[:2],a,.012,ids[:2],ids,'probe-loo')
        e.validate_match(a[:2],a,.012,['new1','new2'],ids,False)
        for q,qid,fit in [(a,ids,False),(a[::-1],ids,True),(a,ids[::-1],True),
                           (a[-2:],ids[-2:], 'probe-loo'),(a,ids,'anything')]:
            with self.assertRaises(ValueError):e.validate_match(q,a,.012,qid,ids,fit)
        tie=p.make_design(np.ones((18,10,4,1,1)),2,1)
        self.assertEqual(tie['ties'],945)
        self.assertEqual(tie['pairs'],pm.matchings()[0])
        direct=pm._cut(set(map(int,np.random.Generator(np.random.PCG64(np.random.SeedSequence(
                 [420190,2,1,1]))).permutation(10)[:5]+1)),('O','D'))
        self.assertEqual(tie['random_selected'],direct)

    def test_anchor_ties_stable_area_and_budget(self):
        x=np.array([2,4,1,3,4,1,1,4],np.float32).reshape(2,2,2)
        y=np.array([1,1,2,0,0,2,2,1],np.float32).reshape(x.shape)
        z=p.transfer(x,y)
        for t in (0,1,2,3,4,5):self.assertEqual(int((x>t).sum()),int((z>t).sum()))
        np.testing.assert_equal(p.transfer(x,np.ones_like(y)),x)
        ranked=sorted(range(x.size),key=lambda j:(y.flat[j],x.flat[j],j))
        np.testing.assert_equal(z.ravel()[ranked],np.sort(x,axis=None))
        self.assertEqual(p.budget(x,2),4.)
        self.assertGreaterEqual((x>p.budget(x,x.size)).sum(),x.size)
        with self.assertRaises(ValueError):p.budget(x,x.size+1)

    def test_calibration_inherits_own_A_not_B(self):
        a=np.tile(np.arange(20,dtype=np.float32),6).reshape(6,1,4,5);b=a[::-1]+3
        maps={k:a.copy() for k in ('A','P','B','B40','C20','R20')};maps['B']=b
        cuts,k=p.normal_cuts({'A':[13]*5+[14],'B':[20]*5+[21]},maps)
        self.assertEqual(k,30);self.assertEqual(cuts['P'],14);self.assertEqual(cuts['B'],21)
        self.assertEqual(cuts['Bcal'],17);self.assertLessEqual((maps['B']>cuts['Bcal']).sum(),k)

    def test_eight_connected_dev_and_stops(self):
        z=np.zeros((1,2,4,4));z[0,0,0,0]=z[0,0,1,1]=z[0,1,3,3]=1
        self.assertEqual(p.object_risk(z,.5),[{'area':3,'pixels':32,'objects':1,'domains':2,
                                                'max_domain':2,'edge':2,'views':2}])
        dev={c:{m:[dict(area=1,pixels=1000,objects=1,domains=1) for _ in range(5 if c=='Dice' else 6)]
                for m in ['C20','P']} for c in CL}
        self.assertEqual(p.gate(dev,CL)['verdict'],'PASS')
        dev['Bird']['C20'][0]['domains']=20
        self.assertEqual(p.gate(dev,CL)['verdict'],'STOP_DEV_FRAGMENTATION')
        dev['Bird']['C20'][0].update(domains=1,area=1000)
        self.assertEqual(p.gate(dev,CL)['verdict'],'STOP_DEV_RISK')

    @unittest.skipUnless(importlib.util.find_spec('torch') is not None,'torch optional for genuine CPU kernel parity')
    def test_torch_gamma_match_loo_and_readout(self):
        rr=np.random.default_rng(4);a=rr.normal(size=(18,10,3,4,5)).astype('f')
        a=(a/np.linalg.norm(a,axis=-1,keepdims=True)).astype('e');ids=list(range(18))
        gamma=e.gamma(a,device='cpu')
        x=a.astype('f');x/=np.linalg.norm(x,axis=-1,keepdims=True)
        gd=np.einsum('nlhwk,mlhwk->lhwnm',x,x);off=~np.eye(18,dtype=bool)
        self.assertAlmostEqual(gamma,.05*max(float(np.median(np.maximum(2-2*gd[...,off],0))),1e-6),places=6)
        lamps,avg=e.distances(a,a,gamma,ids,ids,fit=True,device='cpu')
        for i,l,h,w in [(0,0,0,0),(7,3,2,2),(17,9,1,0)]:
            best=np.inf
            for y in range(max(0,h-2),min(3,h+3)):
                for xx in range(max(0,w-2),min(4,w+3)):
                    refs=x[:,l,y,xx];valid=np.arange(18)!=i
                    raw=np.maximum(2-2*(refs[valid]@x[i,l,h,w]),0).min()
                    best=min(best,raw+gamma*((y-h)**2+(xx-w)**2)/4)
            self.assertAlmostEqual(lamps[i,l,h,w],best,places=5)
        np.testing.assert_allclose(lamps.mean(1),avg,atol=2e-7)
        np.testing.assert_allclose(e.readout(np.ones((63,63),'f')),1,atol=1e-7)
        check=np.arange(32*32,dtype='f').reshape(32,32)
        np.testing.assert_allclose(e.readout(p.lift(check)),e.readout(check),rtol=0,atol=1e-6)


if __name__=='__main__':unittest.main()
