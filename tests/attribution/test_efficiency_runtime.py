import unittest
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import torch

from tools.attribution import efficiency_runtime as r


class RuntimeTests(unittest.TestCase):
    def test_groups_reject_extra_repeated_wrong_phase_lamps(self):
        a=[(i,0) for i in range(10)]
        self.assertEqual(r.phase_groups('A',a)[0],tuple(range(10)))
        for bad in (a[:-1],a+[(0,1)],a[:-1]+[a[0]],a[:-1]+[(9,1)]):
            with self.assertRaises(ValueError):
                r.phase_groups('A',bad)
        c=[(i,p) for i in range(10) for p in ((0,3) if i<5 else (1,2))]
        self.assertEqual(tuple(map(len,r.phase_groups('C20',c))),(5,5,5,5))
        bad=c.copy()
        bad[1],bad[10]=(0,1),(5,3)
        with self.assertRaises(ValueError):
            r.phase_groups('C20',bad)

    def test_match_boundary_leave_one_and_reference_shape(self):
        torch.manual_seed(4)
        n,h,w,d=18,2,3,7
        bank=r.unit(torch.randn(n,1,h,w,d))
        q=bank[[0]]
        for loo,left in ((False,q),(True,bank)):
            got,avg=r.match(left,bank,.02,loo=loo)
            for y,x in ((0,0),(1,2)):
                ref=[]
                for iy in range(h):
                    for ix in range(w):
                        dists=(2-2*(left[0,0,y,x]@bank[:,0,iy,ix].T)).clamp_min(0)
                        if loo:
                            dists=dists[1:]
                        ref.append(float(dists.min())+.02*((iy-y)**2+(ix-x)**2)/4)
                self.assertAlmostEqual(got[0,0,y,x],min(ref),places=6)
                self.assertAlmostEqual(avg[0,y,x],min(ref),places=6)
        with self.assertRaises(ValueError):
            r.match(q,bank[:-1],.02)

    def test_original_readout_and_sort_stable(self):
        a=np.zeros((12,32,32),dtype=np.float32)
        self.assertEqual(r.pixels(a).shape,(12,224,224))
        aa=np.array([4,1,1,2],dtype=np.float32)
        ab=np.array([0,3,0,3],dtype=np.float32)
        out=r.fa.transfer(aa,ab)
        np.testing.assert_array_equal(out,[1,2,1,4])
        np.testing.assert_array_equal(np.sort(out),np.sort(aa))

    def test_C20_no_unselected_input(self):
        cut=[(i,p) for i in range(10) for p in ((0,3) if i<5 else (1,2))]
        groups=r.phase_groups('C20',cut)
        maps={s:np.full((1,5,32-dy,32-dx),float(s+1),np.float32)
              for s,(dx,dy) in enumerate(r.mm.PHASES)}
        self.assertTrue(np.all(r.fuse('C20',groups,maps,{})==2.5))
        maps[1][0,0,0,0]=np.nan
        with self.assertRaises(ValueError):
            r.fuse('C20',groups,maps,{})

    def test_diagnostic_sync_only_when_enabled(self):
        with patch.object(torch.cuda,'synchronize') as sync:
            self.assertEqual(r.Timer(False).call('foo',lambda:12),12)
            sync.assert_not_called()
            t=r.Timer(True)
            self.assertEqual(t.call('foo',lambda:12),12)
            self.assertEqual(sync.call_count,2)
            self.assertIn('foo',t.seconds)

    def test_rgb_traversal_never_reads(self):
        with TemporaryDirectory() as p:
            with self.assertRaisesRegex(ValueError,'BLOCKED_ASSET path'):
                r.read_rgb(Path(p),[('../not-in-roster',0,'',1024,1024)]*10)


if __name__=='__main__':
    unittest.main()
