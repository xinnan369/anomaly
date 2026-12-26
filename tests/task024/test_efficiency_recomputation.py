"""TASK-024B unit tests on artificial timings/keys (never biological/image data)."""
import csv
import io
import unittest

import numpy as np

from tools.task024.recompute_efficiency import (
    ENC, FIELDS, canonical_bank, check_trace, eqcdf_quantiles, read_ledger, schedule, stats
)


def ledger_rows():
    # Strongly different class sizes/method scales; finite synthetic full requests.
    return [dict(category=c, ordinal=i, round=r, position=p, method=m,
                 seconds=(5+2*i+.25*r+.125*p)*(2 if m=="B40" else 1),
                 reads=120, encoded=12*ENC[m]) for c,i,r,p,m in schedule()]


def as_csv(rows):
    s=io.StringIO(); w=csv.DictWriter(s,FIELDS); w.writeheader(); w.writerows(rows)
    return s.getvalue().encode()


def a_bank():
    return [dict(view=i,phase=0,lamps=list(range(10)),shape=[18,10,32,32,768],
                 gamma=.001, bytes=2*18*10*32*32*768+128,sha256="a"*64) for i in range(12)]


class TestEfficiency(unittest.TestCase):
    def test_complete_balanced_latin_order(self):
        rows, matrices=read_ledger(as_csv(ledger_rows()))
        self.assertEqual(1475,len(rows)); self.assertEqual((5,5,5),matrices["Dice"].shape)
        self.assertEqual((6,5,5),matrices["Tube"].shape)
        for c,raw in matrices.items():
            self.assertTrue(np.isfinite(raw).all())
            for i in range(len(raw)):
                rr=[a for a in rows if a["category"]==c and a["ordinal"]==i]
                self.assertEqual(25,len({(a["method"],a["position"]) for a in rr}))

    def test_missing_or_duplicate(self):
        rows=ledger_rows()
        with self.assertRaises(ValueError): read_ledger(as_csv(rows[:-1]))
        with self.assertRaises(ValueError): read_ledger(as_csv(rows[:-1]+rows[-2:-1]))

    def test_order_matters(self):
        rows=ledger_rows(); rows[0],rows[1]=rows[1],rows[0]
        with self.assertRaises(ValueError): read_ledger(as_csv(rows))

    def test_input_count_and_nonfinite_time(self):
        rows=ledger_rows(); rows[0]["reads"]=110
        with self.assertRaises(ValueError): read_ledger(as_csv(rows))
        rows=ledger_rows(); rows[-1]["seconds"]="nan"
        with self.assertRaises(ValueError): read_ledger(as_csv(rows))

    def test_equal_class_empirical_quantile_not_pooled(self):
        # Equal class mass with one zero versus five tens -> CDF(0)=0.5.
        self.assertEqual([0,10],eqcdf_quantiles([np.array([0]),np.full(5,10)],[1,5]))
        self.assertEqual(10,np.median([0,10,10,10,10,10]))

    def test_repeats_medians_bootstrap_and_loco(self):
        _, raw=read_ledger(as_csv(ledger_rows()))
        # Same paired object under two method scales; wildly vary specimen time
        # and corrupt one repeat. The intended paired bootstrap remains exactly 50%.
        for v in raw.values():
            for i in range(len(v)):
                v[i,:,3]=1+3*i;v[i,:,4]=2*(1+3*i)
                v[i,-1,3]=1e8
        overall,_,co,p=stats(raw)
        for k in ("saving_pct","ci_low_pct","ci_high_pct"):
            self.assertAlmostEqual(p[k],50)
        self.assertAlmostEqual(overall[3]["mean_s"]*2, overall[4]["mean_s"])
        self.assertTrue(all(x["leave_out_saving_pct"]==50 for x in co))

    def test_actual_keys_sha_and_batch_shape(self):
        bank=a_bank(); can=canonical_bank(bank,"A"); keys,batch=can
        t=dict(reads=120,encoded=120,match_keys=keys,reference_keys=keys,
               encode_batches=batch,batch_shapes=[[20,3,448,448] for _ in batch],
               reference_blob_sha256=[v["sha256"] for v in bank],
               reference_sizes=[v["bytes"] for v in bank],referenced_bytes=sum(v["bytes"] for v in bank))
        check_trace(t,bank,can,"A")
        t["reference_blob_sha256"][0]="b"*64
        with self.assertRaises(ValueError): check_trace(t,bank,can,"A")
        t["reference_blob_sha256"][0]="a"*64; t["batch_shapes"][0]=[20,3,224,224]
        with self.assertRaises(ValueError): check_trace(t,bank,can,"A")

    def test_bank_fp16_footprint_and_illumination_count(self):
        bank=a_bank(); bank[0]["bytes"]-=1
        with self.assertRaises(ValueError): canonical_bank(bank,"A")
        bank=a_bank(); bank[0]["lamps"][0]=1
        with self.assertRaises(ValueError): canonical_bank(bank,"A")


if __name__=="__main__":
    unittest.main()