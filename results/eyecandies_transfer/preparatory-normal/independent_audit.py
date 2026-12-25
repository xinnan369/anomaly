"""Independent verification and aggregate-only export for TASK-022 preparatory normal results."""
import argparse, hashlib, json, math, time
from pathlib import Path
from itertools import combinations
from datetime import datetime,timezone
import numpy as np
CLASS=('CandyCane','ChocolateCookie','ChocolatePraline','Confetto','GummyBear','HazelnutTruffle','LicoriceSandwich','Lollipop','Marshmallow','PeppermintCandy')
METHOD=('A6','B12','P12','R12','C12','B24')
def require(ok,msg):
    if not ok:raise ValueError(msg)
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def lsum(x):
    total=0.0
    for z in x:total+=z
    return total
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def canonical(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def matchings(q):
    if not q:yield ();return
    a,*rest=q
    for b in rest:
        for pairs in matchings(tuple(z for z in rest if z!=b)):yield ((a,b),)+pairs
def rng(seed,c,stream):return np.random.Generator(np.random.PCG64(np.random.SeedSequence(seed,spawn_key=(CLASS.index(c),stream))))
def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--job',type=Path,required=True);a.add_argument('--result',type=Path,required=True);o=a.parse_args()
    job=o.job.resolve(strict=True);out=job/'preparatory_fit';begin=time.monotonic()
    co=read(out/'contract.json');fin=read(out/'all-classes-preparatory-summary.json');rb=read(job/'native-normal-readback-summary.json')
    require(fin['status']=='PASS_PREPARATORY_NORMAL_ONLY_NOT_FORMAL_FREEZE' and fin['test_specimens_opened']==0 and not fin['formal_normal_freeze_created'] and set(fin['classes'])==set(CLASS),'unexpected formal or incomplete scope')
    require(fin['contract']==co and fin['counts']==[180,500,500] and rb['normal_files']==66000 and rb['normal_specimens']==11000 and rb['all_hashes_match'],'custody/roles mismatch')
    require(sha(job/'normal-extraction-summary.json')==co['extraction_sha256']==rb['extraction_sha256'] and sha(job/'native-normal-readback-summary.json')==fin['native_readback_sha256'],'custody hash mismatch')
    eq=read(out/'native-gather-equivalence.json');require(fin['native_gather_equivalence']==eq and eq['status']=='PASS_NATIVE_READBACK_EQUIVALENCE' and eq['readback_sha256']==fin['native_readback_sha256'],'I/O equivalence mismatch')
    data=[];verified=0;den=50*224*224;max_q_ulp=0.0
    for c in CLASS:
        cd=out/c;seal=read(cd/'sealed-preparatory.json')
        require(seal['status']=='SEALED_PREPARATORY_NORMAL_ONLY' and seal['contract_digest']==canonical(co),'seal contract')
        for path,h in seal['artifacts'].items():
            p=cd/path;require(p.resolve().is_relative_to(cd.resolve()) and p.is_file() and not p.is_symlink() and sha(p)==h,'artifact hash mismatch');verified+=1
        for phase,(h,w) in zip(('O','H','V','D'),((32,32),(32,31),(31,32),(31,31)),strict=True):
            b=np.load(cd/'bank'/(phase+'.npy'),mmap_mode='r',allow_pickle=False)
            require(b.shape==(18,6,h,w,768) and b.dtype==np.float16,'bank shape or dtype mismatch');del b
        v=read(cd/'item-statistics.private.json');pub=seal['public_summary']
        require(pub==fin['classes'][c] and [v[k] for k in ('fit_loo','fit_ref_per_loo','calibration','development')]==[18,17,50,50],'role assertion')
        expected=read(job/(c+'.normal-private.json'));idrec=read(cd/'normal-identities.private.json')
        require(set(idrec['records'])=={'train','val'},'normal-only record')
        stored={r:{v['id']:[v['lights'][str(i)] for i in range(6)] for v in expected['rows'][r].values()} for r in ('train','val')}
        require(idrec['records']==stored,'custody binding')
        t=sorted(map(int,expected['rows']['train']));vl=sorted(map(int,expected['rows']['val']))
        ti=[t[i] for i in rng(420220,c,0).permutation(1000)][:18];vi=[vl[i] for i in rng(420220,c,1).permutation(100)]
        need={'reference':[expected['rows']['train'][str(i)]['id'] for i in ti],'calibration':[expected['rows']['val'][str(i)]['id'] for i in vi[:50]],'development':[expected['rows']['val'][str(i)]['id'] for i in vi[50:]]}
        require(need==idrec['roles'] and not set(vi[:50])&set(vi[50:]),'frozen role selection mismatch')
        d=v['design'];edges=list(combinations(range(1,7),2));cost=dict(zip(edges,d['distances'],strict=True));require(d['edge_order']==[list(z) for z in edges] and all(math.isfinite(x) and x>=0 for x in cost.values()),'design edges')
        rank=sorted((lsum(cost[e] for e in pairs),pairs) for pairs in matchings(tuple(range(1,7))));require(len(rank)==15,'matchings')
        best,pairs=rank[0];require(d['pairs']==[list(e) for e in pairs] and d['ties']==sum(x==best for x,_ in rank),'matching not optimal or tie mismatch')
        R=lsum(cost.values())/180;C=best/36
        require(d['expected_C']==C and d['expected_R']==R,'expected contrast Q mismatch')
        for rounded,independent in ((C,math.fsum(cost[e] for e in pairs)/36),(R,math.fsum(cost.values())/180)):
            ulps=abs(rounded-independent)/math.ulp(rounded);require(ulps<=8,'Q summation discrepancy exceeds FP rounding');max_q_ulp=max(max_q_ulp,ulps)
        B=list(map(int,rng(420221,c,0).permutation(tuple(range(1,7)))))
        Rpos=sorted(map(int,rng(420221,c,1).permutation(tuple(range(1,7)))[:3]))
        Cpos=sorted(map(int,[e[k] for e,k in zip(pairs,rng(420221,c,2).integers(0,2,3))]))
        require(d['B']==B and d['R']==Rpos and d['C']==Cpos,'frozen orientation mismatch')
        pc=v['calibration_item_p99'];cal=v['calibration_alarm_pixels'];dev=v['development_alarm_pixels'];cuts=v['cuts']
        require(set(pc)==set(cal)==set(dev)==set(cuts)==set(METHOD),'method coverage')
        for m in METHOD:
            require(len(pc[m])==len(cal[m])==len(dev[m])==50 and all(math.isfinite(i) for i in pc[m]),'normal item list')
            require(cuts[m]==sorted(pc[m])[math.ceil(.95*49)],'higher-quantile threshold mismatch')
            require(all(isinstance(x,int) and 0<=x<=224**2 for x in cal[m]+dev[m]),'invalid alarm count')
        require(cuts['A6']==cuts['P12'] and pc['A6']==pc['P12'] and cal['A6']==cal['P12'] and dev['A6']==dev['P12'],'P12 area/risk mismatch')
        calarea={m:sum(cal[m])/den*100 for m in METHOD};devarea={m:sum(dev[m])/den*100 for m in METHOD}
        data.append(dict(category=c,normal_expected_C= C,normal_expected_R=R,expected_Q_ratio=(None if R==0 else C/R),
                         calibration_mean_pixel_alarm_pct=calarea,development_mean_pixel_alarm_pct=devarea,
                         normal_dev_specimens_with_any_alarm={m:sum(x>0 for x in dev[m]) for m in METHOD},
                         bank_seconds=pub['bank_seconds'],mean_query_s=pub['mean_query_s'],peak_allocated_mib=pub['peak_cuda_allocated_mib']))
        print('verified',c,flush=True)
    result=dict(status='PASS_PREPARATORY_NORMAL_RUN_INDEPENDENT_AUDIT',utc=datetime.now(timezone.utc).isoformat(),scope='normal-only source-limited evidence, no public evaluation or formal normal freeze',
                verified_artifacts=verified,independent_summation_max_Q_ulp=max_q_ulp,rounding_note='Explicit left-to-right accumulator reproduces frozen Python 3.11 summation bit exactly; independent compensated math.fsum compared in ulp. Initial native Python 3.13 built-in sum differs by 1 ulp for CandyCane Q_R.',normal_reference=180,normal_calibration=500,normal_development=500,normal_cohort_identity_files_verified=66000,
                P12_exact_A6_area_all_calibration_and_development=True,matching_optimal_and_rng_verified_classes=10,threshold_higher_recomputed_classes=10,
                class_rows=data,normal_mean_C_over_R=(sum(x['normal_expected_C'] for x in data)/sum(x['normal_expected_R'] for x in data) if sum(x['normal_expected_R'] for x in data)>0 else None),
                macro_calibration_pixel_alarm_pct={m:sum(x['calibration_mean_pixel_alarm_pct'][m] for x in data)/10 for m in METHOD},
                macro_development_pixel_alarm_pct={m:sum(x['development_mean_pixel_alarm_pct'][m] for x in data)/10 for m in METHOD},
                actual_test_payloads_opened=0,elapsed_seconds=round(time.monotonic()-begin,2))
    with o.result.open('x',encoding='utf-8',newline='\n') as f:json.dump(result,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n')
    print('PASS independent preparatory audit')
if __name__=='__main__':main()
