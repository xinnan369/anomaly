"""Synthetic-only tests of the frozen TASK-022 regional-score interface.
No dataset, prediction state, images, labels or CUDA use. No scoring implementation changes.
"""
import argparse, copy, json, math, os, sys, warnings
from pathlib import Path
import numpy as np

def require(ok,msg):
    if not ok: raise AssertionError(msg)

def brute_grouped_ap(z,m):
    a=np.asarray(z).ravel();p=np.asarray(m,bool).ravel()
    P=int(p.sum())
    if not P:return None
    keys,which=np.unique(a,return_inverse=True)
    all_count=np.bincount(which,minlength=len(keys))[::-1]
    pos_count=np.bincount(which,weights=p.astype(np.int64),minlength=len(keys))[::-1]
    return float(np.sum((pos_count/P)*np.cumsum(pos_count)/np.cumsum(all_count)))

def explicit_integral(p,n,limit):
    # Independent normalized trapezoid area, clipped at the FPR cap; no ADEval API calls.
    P,N=math.fsum(map(float,p)),math.fsum(map(float,n))
    if P==0 or N==0:return None
    fp=np.cumsum(n[::-1],dtype=np.float64)/N;tp=np.cumsum(p[::-1],dtype=np.float64)/P
    result=[]
    for x0,x1,y0,y1 in zip(fp,fp[1:],tp,tp[1:]):
        if x1<=x0 or x0>=limit:continue
        width=min(x1,limit)-x0
        if width<=0:continue
        yend=y0+(y1-y0)*width/(x1-x0)
        result.append(float(width*(y0+yend)/2))
    return math.fsum(result)/limit

def run(repo):
    os.environ['CUDA_VISIBLE_DEVICES']=''
    sys.path.insert(0,str(repo))
    from tools.task022 import statistics as st,score,design
    from tools.attribution.phase_revised_metrics import region_histograms_bound,MetricBlocked
    w=np.array([[1,1],[2,0],[0,2],[1,1]],dtype=np.int32)
    z0=np.arange(224*224,dtype=np.float32).reshape(224,224)/np.float32(224*224)
    z=np.stack([z0,z0]).astype(np.float32)
    y=np.array([0,1],dtype=np.int32)
    low=np.zeros(z.shape,bool);low[1,0:4,0:4]=True
    require(low.any() and (~low).any(),'zero-integral case must have both classes')
    ratio=float(np.count_nonzero((z>float(z[low].max()))&~low)/np.count_nonzero(~low))
    require(ratio>.30,'positive scores must be below FPR crossing')
    receipt={}
    with warnings.catch_warnings(record=True) as trace:
        warnings.simplefilter('always')
        try:region_histograms_bound(z[:,None],low[:,None],'cpu',receipt=receipt)
        except MetricBlocked as exc:low_error=str(exc)
        else:raise AssertionError('known zero-area implementation issue no longer reproduces; review dependency')
    p=np.asarray(receipt['positive']).sum(0);n=np.asarray(receipt['negative']).sum(0)
    require(math.fsum(p)>0 and math.fsum(n)>0,'genuine defined histogram denominators required')
    cuts=receipt['cut'];require(cuts['straddles'] and cuts['rect_denominator']==0 and cuts['left'][1]==cuts['right'][1]==0,'wrong cut segment')
    low_ind={str(cap):explicit_integral(p,n,cap) for cap in (.30,.05)}
    require(all(v==0 for v in low_ind.values()) and all(receipt[str(cap)]['reference']==receipt[str(cap)]['actual']==0 for cap in (.30,.05)),'zero area not recovered independently')
    require(not receipt['official_30_finite'] and any('invalid value encountered in scalar divide' in str(t.message) for t in trace),'official nonfinite zero-cut failure not reproduced')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning);wrapped_low,draws_low=st.metrics(z,low,y,float(z.max()),w)
    expect_low=brute_grouped_ap(z,low);require(wrapped_low['aupro']['status']=='BLOCKED_METRIC' and abs(wrapped_low['ap_fraction']-expect_low)<1e-14 and np.isfinite(draws_low[0]),'AP lost on genuine regional zero bug')
    zero_case=dict(cut=cuts,positive_pixels=int(low.sum()),background_pixels=int((~low).sum()),background_above_all_positive_fraction=ratio,
       independent_histogram_integrals=low_ind,official_finite=False,official_error=low_error,wrapper_regional_status=wrapped_low['aupro']['status'],pixel_AP=wrapped_low['ap_fraction'],independent_AP=expect_low,observed_AP_draw_finite=True)
    # Undefined from missing denominator: ensure backend is not even called. Synthetic edge cases only.
    calls=[]
    def forbidden(*args):calls.append(1);raise AssertionError('backend called on undefined mask')
    no_pos,none_draw=st.metrics(z,np.zeros_like(low),y,0.,w,aupro=forbidden)
    no_bg,all_draw=st.metrics(z,np.ones_like(low),np.ones(2,dtype=np.int32),0.,w,aupro=forbidden)
    require(not calls and no_pos['aupro']['status']=='UNDEFINED' and no_pos['ap_fraction'] is None and np.isnan(none_draw[0]),'missing positive denominator')
    require(no_bg['aupro']['status']=='UNDEFINED' and no_bg['ap_fraction']==1. and all_draw[0]==1.,'missing background denominator')
    # Defined real library path at positive region near top rank.
    high=np.zeros_like(low);high[1].flat[int(np.argmax(z[1]))]=True
    hr={};hp,hn,raw=region_histograms_bound(z[:,None],high[:,None],'cpu',receipt=hr)
    high_wr,high_draw=st.metrics(z,high,y,0.,w)
    ex={str(cap):explicit_integral(hp.sum(0),hn.sum(0),cap) for cap in (.30,.05)}
    require(high_wr['aupro']['status']=='OK' and abs(raw-ex['0.3'])<1e-10 and abs(high_wr['aupro']['AUPRO05']-ex['0.05'])<1e-10,'valid backend independent area')
    # A separate injected nonfinite backend (not an observed library error or valid zero proof).
    def nonfinite(*args):return hp,hn,float('nan')
    bad,bad_draw=st.metrics(z,high,y,0.,w,aupro=nonfinite)
    require(bad['aupro']['status']=='BLOCKED_METRIC' and bad['ap_fraction']==high_wr['ap_fraction'] and np.array_equal(bad_draw,high_draw,equal_nan=True),'optional NaN erased AP')
    badhist=hp.copy();badhist[0,0]=np.nan
    def invalid_hist(*args):return badhist,hn,raw
    badh,badh_draw=st.metrics(z,high,y,0.,w,aupro=invalid_hist)
    require(badh['aupro']['status']=='BLOCKED_METRIC' and badh['ap_fraction']==high_wr['ap_fraction'] and np.array_equal(badh_draw,high_draw,equal_nan=True),'optional invalid histogram erased AP')
    # Frozen public aggregate retains AP where even one of ten optional endpoints is missing.
    synthetic_rows={}
    for i,c in enumerate(design.CLASSES):
        vals={m:copy.deepcopy(high_wr if i else bad) for m in design.METHODS}
        synthetic_rows[c]=dict(cohort={'synthetic_only':True},methods=vals,directions={},observed_pixel_MSE_to_B24={},F24_node_MSE={},normal_expected_Q={})
    agg=score.publishable_rows(synthetic_rows)['equal_class_macro']
    require(all(agg[m]['AP']['defined_classes']==10 and agg[m]['AP']['equal_class_mean']==high_wr['ap_fraction'] and agg[m]['AUPRO30']['defined_classes']==9 and agg[m]['AUPRO30']['equal_class_mean'] is None and agg[m]['AUPRO05']['defined_classes']==9 and agg[m]['AUPRO05']['equal_class_mean'] is None for m in design.METHODS),'aggregate fabricated missing-region macro or suppressed AP')
    return dict(status='PASS_SYNTHETIC_BOUNDARY_CHARACTERIZATION_WITH_KNOWN_OFFICIAL_ZERO_AREA_BUG',synthetic_only=True,cuda_allowed=False,
      actual_dataset_or_test_reads=0,formal_scoring_changes=False,formal_freeze_created=False,
      known_defined_zero_area=zero_case,
      no_positive=dict(region_status=no_pos['aupro']['status'],pixel_AP=no_pos['ap_fraction'],backend_calls=0),
      no_background=dict(region_status=no_bg['aupro']['status'],pixel_AP=no_bg['ap_fraction'],backend_calls=0),
      good_fixture=dict(region_status=high_wr['aupro']['status'],official_30=raw,independent_integrals=ex,pixel_AP=high_wr['ap_fraction']),
      injected_optional_nonfinite=dict(regional_status=bad['aupro']['status'],pixel_AP=bad['ap_fraction'],same_AP_draws=True,undefined_draws=int(np.isnan(bad_draw).sum())),
      injected_invalid_histogram=dict(regional_status=badh['aupro']['status'],pixel_AP=badh['ap_fraction'],same_AP_draws=True,undefined_draws=int(np.isnan(badh_draw).sum())),
      synthetic_ten_class_macro_example=agg['A6'],
      proposed_only='Defined zero-cut special case requires verified positive AND negative histogram mass, actual nonnegative 52-bin histograms, straddling crossing with y0=y1=0, independent integrals agree and exact zero; nonfinite outside that narrow case remains blocked. Undefined mask mass remains UNDEFINED. No code change proposed as already executed.')
if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--repo',type=Path,required=True);a.add_argument('--out',type=Path,required=True);o=a.parse_args()
    result=run(o.repo.resolve(strict=True))
    with o.out.open('x',encoding='utf-8',newline='\n') as f:json.dump(result,f,sort_keys=True,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps(result,sort_keys=True,indent=2,allow_nan=False))
