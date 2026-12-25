"""Post-score failed-mask custody diagnostic; never scores, adjusts masks, or reads prediction arrays.
Only classes already failed by the frozen label/union gate are audited; aggregates only.
"""
import argparse,hashlib,json,os,sys,ast
from pathlib import Path
from io import BytesIO
import numpy as np
from PIL import Image
import yaml
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def need(v,m):
    if not v:raise ValueError(m)
def main():
    a=argparse.ArgumentParser()
    for x in ('repo','job','out'):a.add_argument('--'+x,type=Path,required=True)
    o=a.parse_args();repo=o.repo.resolve(strict=True);j=o.job.resolve(strict=True);s=j/'state';root=j/'dataset'
    os.environ['CUDA_VISIBLE_DEVICES']='';sys.path.insert(0,str(repo))
    from tools.task022 import io,design as d,custody
    code=io.frozen();normal,r=io.normal_guard(s,code)
    score=read(s/'score'/'summary.json');exit_=read(j/'score-exit-recovery-verified.json');need(exit_['score_process_exited'] and exit_['exit_code'] is None and exit_['controller_reached_post_WaitForExit_path'] and exit_['summary_sha256']==sha(s/'score'/'summary.json') and exit_['score_stdout_sha256']==sha(j/'score.stdout') and exit_['score_status_line']==(score['status']+' '+str(len(score['covered_classes']))+' / 10'),'post-score only with observed completion')
    labels=read(s/'label-custody.json');rgb=read(s/'rgb-custody.json');complete=read(s/'public-prediction'/'complete.json')
    need(labels['complete_prediction_sha256']==sha(s/'public-prediction'/'complete.json') and complete['public_items']==500 and len(complete['seals'])==10 and labels['public_items']==500,'all-seals custody')
    result={}
    for c,reason in score['failures'].items():
        union_failure=reason=='ValueError: official label or mask union mismatch'
        cohort_failure=reason.startswith('ValueError: official metadata: counts not 25/25: ')
        if not (union_failure or cohort_failure):continue
        folder=io.rawdir(root,c,'test_public');rows=labels['classes'][c];need(len(rows)==50 and set(rows)==set(rgb['classes'][c]),'failed class role binding')
        counts=dict(inspected_objects=0,normal_objects=0,abnormal_objects=0,union_mismatch_objects=0,normal_nonempty_combined_objects=0,normal_nonempty_union_objects=0,
                    combined_only_foreground_pixels=0,component_union_only_foreground_pixels=0,combined_empty_abnormal_objects=0,disagreed_normal_objects=0,disagreed_abnormal_objects=0)
        for sid,hs in rows.items():
            need(set(hs)==set(custody.SUFFIXES),'label suffix mismatch')
            def member(q):return io.verified_bytes(io.below(folder,sid+'_'+q),hs[q])
            meta=yaml.safe_load(member('metadata.yaml').decode('utf-8'));y=meta['anomalous'];need(type(y) in (bool,int) and y in (0,1),'binary metadata')
            shape=rgb['classes'][c][sid]['shape']
            def mask(k):
                with Image.open(BytesIO(member(k))) as im:
                    need(im.format=='PNG' and im.mode=='L' and list(im.size)==shape,'official mask format/shape')
                    return np.asarray(im)>0
            full=mask('mask.png');un=np.zeros_like(full)
            for key in ('bumps','dents','colors','normals'):un|=mask(key+'_mask.png')
            err=not np.array_equal(full,un)
            counts['inspected_objects']+=1;counts['normal_objects']+=int(y==0);counts['abnormal_objects']+=int(y==1)
            counts['union_mismatch_objects']+=int(err);counts['normal_nonempty_combined_objects']+=int(y==0 and full.any());counts['normal_nonempty_union_objects']+=int(y==0 and un.any());counts['combined_empty_abnormal_objects']+=int(y==1 and not full.any())
            counts['combined_only_foreground_pixels']+=int((full&~un).sum());counts['component_union_only_foreground_pixels']+=int((un&~full).sum())
            counts['disagreed_normal_objects']+=int(err and y==0);counts['disagreed_abnormal_objects']+=int(err and y==1)
        if union_failure:
            need(counts['union_mismatch_objects']>0 or counts['normal_nonempty_combined_objects']>0,'original union gate failure not reproduced')
            counts['original_frozen_failure']='OFFICIAL_LABEL_OR_MASK_UNION_MISMATCH'
        else:
            recorded=ast.literal_eval(reason.split('counts not 25/25: ',1)[1]);need((counts['normal_objects'],counts['abnormal_objects'])==(recorded['normal'],recorded['abnormal']) and counts['normal_objects']!=25 and counts['union_mismatch_objects']==counts['normal_nonempty_combined_objects']==0,'original cohort mismatch not reproduced')
            counts['original_frozen_failure']='OFFICIAL_METADATA_COUNTS_NOT_25_25'
        result[c]=counts;print(c,counts,flush=True)
    report=dict(status='POST_SCORE_FAILED_MASK_INTEGRITY_ONLY',classes=result,score_summary_sha256=sha(s/'score'/'summary.json'),
                failed_classes_investigated=len(result),prediction_map_reads=0,RGB_reads=0,models_called=0,no_mask_changes=True,no_rescoring=True,no_sample_or_threshold_selection=True)
    with o.out.open('x',encoding='utf-8',newline='\n') as f:json.dump(report,f,sort_keys=True,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps(report,sort_keys=True,indent=2))
if __name__=='__main__':main()
