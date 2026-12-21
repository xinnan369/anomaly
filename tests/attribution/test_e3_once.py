"""No historical test files or private paths in these tests."""
import unittest
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
from pathlib import Path

import numpy as np

from tools.attribution import e3_once as e


class Gate(unittest.TestCase):
    def test_no_direct_asset_access(self):
        with self.assertRaises(e.r.Block):
            e.Archive(e.Monitor())

    def test_duplicate(self):
        with patch.object(e,"LIVE",object()), patch.object(e,"reserve") as reserve:
            with self.assertRaises(e.r.Block):
                e.main()
            reserve.assert_not_called()

    def test_missing_predecessor(self):
        with patch.object(e,"git",return_value="other"),patch.object(e,"device") as gpu:
            with self.assertRaises(e.r.Block):
                e.check_chain(3)
            gpu.assert_not_called()

    def test_incomplete_set(self):
        a=e.Monitor()
        h=SimpleNamespace(a=a)
        with patch.object(e,"LIVE",a),patch.object(e,"targets") as target:
            with self.assertRaises(e.r.Block):
                e.evaluate(h,"Bird")
            target.assert_not_called()

    def test_view_order(self):
        h=object.__new__(e.Archive)
        h.bind=[dict(category="Bird",view=j) for j in reversed(range(12))]
        with self.assertRaises(e.r.Block):
            h.order("Bird")

    def test_target_before_seal(self):
        h=object.__new__(e.Archive)
        h.a=e.Monitor()
        h.a.ready=None
        with patch.object(e,"LIVE",h.a),patch.object(e,"read") as reader:
            with self.assertRaises(e.r.Block):
                h.p("Bird-targets.npz","targets","Bird")
            reader.assert_not_called()

    def test_seal_corruption(self):
        with TemporaryDirectory() as directory:
            path=Path(directory).resolve()/"Bird"
            inputs=dict.fromkeys(e.METHODS,["fixture"])
            maps=dict.fromkeys(e.METHODS,np.zeros((1,12,224,224),np.float32))
            sha=e.p.seal_predictions(path,"Bird",maps,1,"b"*64,inputs)
            with self.assertRaises(ValueError):
                e.p.verified_maps(path,"Bird",sha,"c"*64,inputs)
            with (path/"B40.npy").open("ab") as stream:
                stream.write(b"!")
            with self.assertRaises(ValueError):
                e.p.verified_maps(path,"Bird",sha,"b"*64,inputs)

    def test_fixed_threshold_and_few_lamps(self):
        a=np.zeros((1,12,224,224),np.float32)
        a[0,0,0,:3]=[0,.5,1]
        cuts=dict.fromkeys(e.METHODS,.5)
        maps=dict.fromkeys(e.METHODS,a)
        m=a>0
        rec=e.extra("Bird",maps,m,np.array([False]),cuts,np.ones_like(m))
        self.assertEqual((rec[0]["area"],rec[0]["low_positive"],rec[0]["low_tp"]),(1,2,1))
        self.assertEqual(rec[0]["errors"]["tail"][1],0)

    def test_interval_missing(self):
        self.assertEqual(e.r.ps.interval([1,np.nan,2]),(1.,None,None))

    def test_synthetic_production_readout(self):
        c="Bird"
        h=SimpleNamespace(stage="test",assign=[],bank={c:[]})
        rng=np.random.default_rng(100)
        z=[rng.random((2,10,*shape),dtype=np.float32)
           for shape in [(32,32),(32,31),(31,32),(31,31)]]
        # Use only the approved fit design, never a private archive.
        h.bank[c]=e.read(e.r.HIST/(c+"-design.json"))
        h.assign=e.r.rows(e.r.HIST/"assignments.csv")
        from tools.attribution.fixed_area_math import replay
        a=z[0].mean(1)
        b=np.stack([replay(z[0],a,z[1:],row["design"])[0].reshape(2,-1)
                    for row in h.bank[c]],axis=1)
        h.native=lambda *_:dict(M0=np.repeat(a.reshape(2,1,-1),12,axis=1),M2=b)
        h.lights=lambda *_:z
        design={c:e.read(e.p.NORMAL/"fit/Bird.json")}
        au=e.Monitor()
        au.note=lambda **kw:None
        maps,blocks,*_=e.normal019_compute.category(c,0,2,h,design,au,False)
        self.assertEqual(set(maps),set(e.METHODS))
        self.assertEqual(len(e.p.error_rows(c,blocks,2)),24)
        self.assertTrue(all(x.dtype==np.float32 and x.shape==(2,12,224,224) for x in maps.values()))
