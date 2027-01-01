"""Offline tests for the public manuscript. No dataset or inference environment required."""
from pathlib import Path
import sys,json,csv,unittest,itertools,math,hashlib
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'tools/task025d'))
import reconcile as r
class Checks(unittest.TestCase):
 def test_gate_and_sign_boundaries(self):
  self.assertFalse(r.noninferior(-.2));self.assertTrue(r.noninferior(-.199));self.assertFalse(r.same_budget(.2,0,2,2));self.assertFalse(r.same_budget(.199,.1,2,2));self.assertFalse(r.same_budget(.26,.1,1,2));self.assertTrue(r.same_budget(.2,.1,2,2))
 def test_pair_identity_exact(self):
  from fractions import Fraction as F
  phases=[[F(z) for z in v] for v in ([2,4,1,5],[3,4,4,7],[6,7,9,3],[5,2,2,4])]
  mus=[sum(p)/4 for p in phases];ws=[(p[0]-p[1]-p[2]+p[3])/4 for p in phases];d=[]
  for s,t in itertools.product((-1,1),repeat=2):
   signs=[s,-s,t,-t];c=sum(sum(p[i] for i in ((0,3) if z==1 else (1,2))) for p,z in zip(phases,signs))/8
   err=c-sum(mus)/4;self.assertEqual(err,(s*(ws[0]-ws[1])+t*(ws[2]-ws[3]))/4);d.append(err)
  self.assertEqual(sum(d),0);self.assertEqual(sum(q*q for q in d)/4,((ws[0]-ws[1])**2+(ws[2]-ws[3])**2)/16)
 def test_estimand_from_small_tied_arrays(self):
  rows=[dict(category=c,method=m,x=str(x)) for c,vals in [('a',[.2,.21,.21]),('b',[.1,.08,.12])] for m,x in zip('BCF',vals)]
  a,pos=r.summarize_raw(rows,list('BCF'),'x',100);self.assertEqual(pos,[1,0]);self.assertAlmostEqual(a[1],14.5)
  with self.assertRaises((AssertionError,ValueError)):r.summarize_raw(rows[:-1],list('BCF'),'x',100)
 def test_blocks_and_intervals(self):
  xs=r.read(r.D/'main-results.csv');self.assertEqual(len(xs),10)
  num=lambda x,k:float(x[k])
  for x in xs:
   self.assertAlmostEqual(num(x,'delta_pp'),num(x,'ap_c_pct')-num(x,'ap_b_pct' if x['contrast']=='C-B' else 'ap_full_pct'))
   self.assertTrue(num(x,'adjusted_lo_pp')<=num(x,'ci95_lo_pp')<=num(x,'ci95_hi_pp')<=num(x,'adjusted_hi_pp'))
   self.assertEqual(x['decision'],'NO' if x['block']=='CSEM-MISD' else 'YES')
 def test_no_best_rotation_substitution(self):
  z=r.read(r.D/'directions.csv');self.assertEqual(len(z),9)
  p=r.one(z,formal_primary='1');self.assertEqual((p['lights'],p['rotation']),('6','0'))
  self.assertLess(float(p['C_minus_B_AP_pp']),0);self.assertGreater(float(r.one(z,lights='6',rotation='1')['C_minus_B_AP_pp']),0)
 def test_equal_weight_ratio_not_mean_of_ratios(self):
  z=r.js(r.X/'aggregate.json');q=[x for x in z['rows'] if x['lamps']==6 and x['group']==0];c=[r.one(q,method='C',category=k)['mse_to_full']['all'] for k in ('gear','screw')];b=[r.one(q,method='R',category=k)['mse_to_full']['all'] for k in ('gear','screw')]
  got=r.js(r.D/'recalculation.json')['mechanism']['pixel_C_over_R'];self.assertAlmostEqual(got,sum(c)/sum(b));self.assertGreater(abs(got-sum(a/v for a,v in zip(c,b))/2),.005)
 def test_objects_and_loss_scope(self):
  z=r.read(r.D/'object-counts.csv');self.assertEqual(len(z),6)
  for rule in ('D0','D3'):
   for k,n in [('gear',10),('screw',6)]:
    a=r.one(z,block='CSEM',class_scope=k,rule=rule);self.assertEqual((int(a['fp']),int(a['tn']),int(a['tp']),int(a['fn'])),(n,19-n,19,0))
  self.assertEqual([int(r.one(z,block='M2AD',rule=k)['fp']) for k in ('D0','D3')],[68,94]);self.assertEqual(r.js(r.O/'calibration_gate.json')['methods']['C20']['status'],'UNAVAILABLE')
 def test_cost_denominators(self):
  q=r.js(r.D/'recalculation.json');self.assertAlmostEqual(q['M2AD_timing_V3']['mean_saving_pct'],42.7839240128,9);self.assertEqual(q['real_resource_receipt']['physical_test_encodings'],76*12*4)
  self.assertFalse(q['historical_ci_replay_this_revision']);self.assertFalse(q['new_test_scoring'])
if __name__=='__main__': unittest.main()
