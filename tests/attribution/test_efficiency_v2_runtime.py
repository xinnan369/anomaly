import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from tools.attribution import efficiency_v2_runtime as rt


class V2RuntimeTests(unittest.TestCase):
    def test_same_shape_wrong_lamp_or_phase_is_rejected(self):
        block=rt.Block(0,0,(1,3), (18,2,32,32,768),.01,100,'a'*64)
        expected=[(0,0,1),(0,0,3)]
        q=[rt.Feature(0,0,l,None) for l in (1,3)]
        rt.assert_match_keys(q,block,expected)
        for changed in ([q[0],rt.Feature(0,0,2,None)],
                        [q[0],rt.Feature(0,1,3,None)],list(reversed(q))):
            with self.assertRaisesRegex(ValueError,'matching keys'):
                rt.assert_match_keys(changed,block,expected)

    def test_v2_zero_rows_are_not_real_queries_or_lamps(self):
        torch.manual_seed(11)
        b=torch.randn(18,3,3,2,8)
        q=torch.randn(3,3,2,8)
        block=rt.Block(0,1,(4,2,7),tuple(b.shape),.02,500,'a'*64)
        query=[rt.Feature(0,1,l,x) for l,x in zip(block.lamps,q)]
        actual,_=rt.actual_match(query,block,b,[rt.key(k) for k in query])
        baseline,_=rt.v1.match(rt.v1.unit(q)[None],rt.v1.unit(b),.02)
        self.assertEqual(actual.shape,(1,3,3,2))
        np.testing.assert_allclose(actual,baseline,atol=2e-6,rtol=0.)

    def test_substitute_library_same_shape_same_size_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)
            z=torch.zeros((18,1,32,32,768),dtype=torch.float16)
            b=rt.serialize(p,0,{0:((7,),z)},(.03,0,0,0))
            rt.verify_library(p,b)
            path=rt.v1.bank_path(p,0,0)
            oldsize=path.stat().st_size
            z[0,0,0,0,0]=1
            with path.open('wb') as f:
                np.save(f,z.numpy(),allow_pickle=False)
            self.assertEqual(path.stat().st_size,oldsize)
            with self.assertRaisesRegex(ValueError,'library|LIBRARY'):
                rt.verify_library(p,b)

    def test_independent_trajectory_mutation(self):
        lamps=tuple(range(10))
        plan=[(lamps,(),(),())]*12
        reads=[(j,l) for j in range(12) for l in lamps]
        seq=[(j,0,l) for j,l in reads]
        trace=[seq[i:i+20] for i in range(0,len(seq),20)]
        shape=[(20,3,448,448)]*6
        matched=[(j,0,list(lamps)) for j in range(12)]
        bank=[rt.Block(j,0,lamps,(18,10,32,32,768),.03,1,'a'*64) for j in range(12)]
        rt.verify_trace('A',plan,reads,trace,shape,matched,bank)
        for change in ((0,0,1),(0,1,0)):
            changed=[row.copy() for row in trace]
            changed[0][0]=change
            with self.assertRaisesRegex(ValueError,'encoder trace'):
                rt.verify_trace('A',plan,reads,changed,shape,matched,bank)
        with self.assertRaisesRegex(ValueError,'reference|library'):
            rt.verify_trace('A',plan,reads,trace,shape,matched,bank[::-1])


if __name__=='__main__':
    unittest.main()
