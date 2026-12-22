import unittest
from unittest.mock import patch

import numpy as np
import torch

from tools.attribution import efficiency_v3_fit as f


class FitGuardTests(unittest.TestCase):
    def test_wrong_lamp_order(self):
        f.verify_keys((2,0,1),(2,0,1))
        with self.assertRaises(ValueError):
            f.verify_keys((0,2,1),(2,0,1))

    def test_self_or_wrong_reference_order(self):
        f.verify_refs(f.REFS)
        for invalid in ((0,)+f.REFS[1:], f.REFS[::-1], f.REFS[:-1]):
            with self.assertRaises(ValueError):
                f.verify_refs(invalid)

    def test_padding_row_contamination_is_detectable(self):
        query=torch.ones((1,1,1,1))
        block=f.v2.Block(0,0,(0,), (18,1,1,1,1), .01, 1,'x')
        def observe(q,b,g):
            self.assertEqual(tuple(q.shape),(2,2,1,1,1))
            self.assertTrue(torch.equal(q[0,0],torch.ones((1,1,1))))
            self.assertFalse(q[1].any())
            return np.array([[[[1.]],[[100.]]],[[[1000.]],[[10000.]]]]),np.zeros((2,1,1))
        with patch.object(f.v1,'match',side_effect=observe):
            x,g=f.v2.actual_match([f.v2.Feature(0,0,0,query[0])],block,
                                 torch.ones((18,1,1,1,1)),[(0,0,0)])
        self.assertEqual(x.item(),1.)
        self.assertEqual(g.item(),1.)
        self.assertGreater(f.error(np.array([[1000.]]),g[0])['max_abs'],f.v1.GRID_TOL)


if __name__=='__main__':
    unittest.main()
