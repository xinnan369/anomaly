"""Read-only independent aggregate recomputation from already sealed SCORE artifacts.
Never decodes any RGB, mask, metadata or prediction map, never re-encodes or resamples.
"""
import argparse, json, hashlib, os, sys,time
from pathlib import Path
import numpy as np
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def req(ok,msg):
    if not ok:raise ValueError(msg)
def main():
    a=argparse.ArgumentParser()
    for k in ('repo','job','out'):a.add_argument('--'+k,type=Path,required=True)
    o=a.parse_args();repo=o.repo.resolve(strict=True);job=o.job.resolve(strict=True);state=job/'state'
    os.environ['CUDA_VISIBLE_DEVICES']='';sys.path.insert(0,str(repo))
    from tools.task022 import io,statistics as st,score,design as d
    code=io.frozen();normal,receipt=io.normal_guard(state,code)
    done=read(state/'public-prediction'/'complete.json');req(done['public_items']==500 and done['actual_query_encodings']==12000 and done['normal']==receipt['normal_sha256'] and done['code']==code and set(done['seals'])==set(d.CLASSES),'prediction seal')
    arch=read(job/'archive-audit.json');req(arch['status']=='SEALED_PREDICTIONS_VERIFIED' and arch['objects']==500 and arch['RGB_reads']==arch['label_reads']==arch['model_calls']==0,'archive audit')
    predexit=read(job/'prediction-process-exit.json');req(predexit['exit_code']==0 and predexit['prediction_process_exited'] and predexit['complete_sha256']==sha(state/'public-prediction'/'complete.json'),'actual prediction exit')
    rgb=read(state/'rgb-custody.json');labels=read(state/'label-custody.json');req(rgb['rgb_count']==3000 and rgb['label_payloads_extracted']==0 and rgb['private_payloads_extracted']==labels['private_payloads_extracted']==0
        and labels['label_member_count']==3000 and labels['complete_prediction_sha256']==predexit['complete_sha256'] and labels['rgb_custody_sha256']==sha(state/'rgb-custody.json'),'custody proof')
    sx=read(job/'score-exit-recovery-verified.json');q=state/'score'/'summary.json';summary=read(q)
    req(sx['exit_code'] is None and sx['score_process_exited'] and sx['controller_reached_post_WaitForExit_path'] and sx['summary_sha256']==sha(q)
        and sx['score_stdout_sha256']==sha(job/'score.stdout') and sx['original_controller_failure_sha256']==sha(job/'post-prediction-controller-v3-result.json')
        and sx['score_status_line']==(summary['status']+' '+str(len(summary['covered_classes']))+' / 10')
        and (job/'score.stdout').read_text(encoding='utf-8').strip().splitlines()[-1]==sx['score_status_line'] and summary['code']==code,'observed score completion proof; OS code unrecorded')
    out={};draw={};regions={m:dict(defined=0,zero_cut=0,undefined=0,blocked=0) for m in d.METHODS}
    for c in d.CLASSES:
        p=state/'score';sealp=p/(c+'-sealed.json')
        if not sealp.exists():continue
        seal=read(sealp);raw=p/(c+'.json');dw=p/(c+'.npz')
        req(seal['out']==sha(raw) and seal['draws']==sha(dw) and seal['prediction']==done['seals'][c],'score seal changed')
        v=read(raw);out[c]=v
        req(v['category']==c and v['actual_test_encodings']==1200 and v['cohort']['normal']==25 and v['cohort']['abnormal']==25 and set(v['methods'])==set(d.METHODS) and len(v['directions'])==28,'official scored cohort')
        req(v['methods']['A6']['fixed']['alarm_areas']==v['methods']['P12']['fixed']['alarm_areas'] and len(v['methods']['A6']['fixed']['alarm_areas'])==50,'A6/P12 area preservation')
        with np.load(dw,allow_pickle=False) as z:
            draw[c]={k:z[k] for k in z.files};req(all(arr.shape==(10001,) for arr in draw[c].values()),'fixed bootstrap draws missing')
            req(set(d.METHODS)<=set(draw[c]),'missing primary draws')
        for m,a in v['methods'].items():
            region=a['aupro'];status=region['status']
            if status=='OK':
                regions[m]['defined']+=1
                if 'zero_cut_receipt' in region:
                    b=region['zero_cut_receipt'];req(b['status']=='DEFINED_ZERO_CUT' and b['official_30']=='nan' and b['hist_positive_mass']>0 and b['hist_background_mass']>0 and b['cut']['left'][1]==b['cut']['right'][1]==0 and b['independent_AUPRO30']==b['independent_AUPRO05']==region['AUPRO30']==region['AUPRO05']==0,'bad zero special case')
                    regions[m]['zero_cut']+=1
            elif status=='UNDEFINED':regions[m]['undefined']+=1
            elif status=='BLOCKED_METRIC':regions[m]['blocked']+=1
            else:raise ValueError('unknown optional region status')
        print("independent score artifact",c,flush=True)
    req(summary['covered_classes']==list(out) and set(summary['failures'])==set(d.CLASSES)-set(out),'status coverage')
    expected=score.publishable_rows(out);req(expected==summary['aggregate_metrics'],'de-identified aggregate summary mismatch')
    main=st.summary(draw) if len(draw)==10 else None;req(main==summary['main'],'paired bootstrap aggregate/CI mismatch')
    st0="SCORED" if main and not summary['failures'] else "PARTIAL"
    if st0=="SCORED" and any(v["aupro"]["status"]!="OK" for rr in out.values() for v in rr["methods"].values()):st0="PARTIAL_REGIONAL_ENDPOINT"
    if main and any(main["contrasts_pp"][k]["gate"]=="INCONCLUSIVE" for k in ("C12-B12","C12-B24")):st0="INCONCLUSIVE_PRIMARY"
    req(summary['status']==st0,'disposition mismatch')
    result=dict(status='PASS_INDEPENDENT_SEALED_SCORE_AGGREGATE_RECOMPUTATION',actual_score_status=st0,covered_class_count=len(out),
        actual_scored_specimens=50*len(out),actual_public_predictions=500,actual_query_encodings=12000,
        score_class_seals_verified=len(out),score_OS_exit_code=None,score_main_completion_observed=True,fixed_paired_draw_count_per_class=10000,draws_recalculated_or_resampled=False,
        summary_sha256=sha(q),prediction_complete_sha256=sha(state/'public-prediction'/'complete.json'),
        rgb_custody_sha256=sha(state/'rgb-custody.json'),label_custody_sha256=sha(state/'label-custody.json'),
        label_private_samples_read=0,RGB_reads=0,label_reads=0,prediction_map_reads=0,model_calls=0,
        optional_region_status_by_method=regions,all_score_numeric_aggregates_exact=True,source_limitations=receipt['handoff']['source_limitations'])
    with o.out.open('x',encoding='utf-8',newline='\n') as f:json.dump(result,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n')
    print(json.dumps(result,indent=2,sort_keys=True,allow_nan=False))
if __name__=='__main__':main()
