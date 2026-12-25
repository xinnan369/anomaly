"""Read-only normal-preparatory artifact-to-formal-contract compatibility audit.
Never constructs release binding, normal.json, formal normal-freeze or prediction/score states.
Reads existing sealed normal-only summaries and artifact bytes, not dataset pixels.
"""
import argparse,hashlib,json,os,sys,time,math
from pathlib import Path
import numpy as np
def req(ok,msg):
    if not ok:raise ValueError(msg)
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def digest(obj):return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def main():
    a=argparse.ArgumentParser()
    for p in ('repo','job','out'):a.add_argument('--'+p,type=Path,required=True)
    o=a.parse_args();repo=o.repo.resolve(strict=True);job=o.job.resolve(strict=True);fit=job/'preparatory_fit'
    os.environ['CUDA_VISIBLE_DEVICES']=''
    sys.path.insert(0,str(repo))
    from tools.task022 import io,design as d
    code=io.frozen()
    req(code=='7bb7b45beeed80689a6a74751a0d9d2b4564d903','frozen protocol')
    req(not (io.RESULT/'normal-freeze.json').exists(),'formal receipt unexpectedly exists: do not touch')
    for p in ('normal.json','normal-freeze-for-commit.json','public-prediction','score'):
        req(not (fit/p).exists(),'formal state unexpectedly exists')
    try:
        io.normal_guard(fit,code)
    except FileNotFoundError:guard='DENIED_MISSING_FORMAL_RECEIPT'
    else:raise AssertionError('formal normal guard unexpectedly admitted prep state')
    c=read(fit/'contract.json');f=read(fit/'all-classes-preparatory-summary.json')
    extract=read(job/'normal-extraction-summary.json');rb=read(job/'native-normal-readback-summary.json')
    req(f['status']=='PASS_PREPARATORY_NORMAL_ONLY_NOT_FORMAL_FREEZE' and f['counts']==[180,500,500] and f['test_specimens_opened']==0 and not f['formal_normal_freeze_created'],'bad existing scope')
    req(f['contract']==c and not c['formal_public_test_authorized'] and c['protocol_commit']==code and set(f['classes'])==set(d.CLASSES),'bad existing contract')
    req(sha(job/'normal-extraction-summary.json')==c['extraction_sha256']==rb['extraction_sha256'] and c['private_manifests_digest']==rb['private_manifests_digest'] and sha(job/'native-normal-readback-summary.json')==f['native_readback_sha256'],'custody binding')
    req(extract['normal_files']==rb['normal_files']==66000 and extract['audited_normal_specimens']==rb['normal_specimens']==11000 and rb['all_hashes_match'] and not rb['test_members_opened'],'normal full audit')
    rhash=digest({k:sha(job/(k+'.normal-private.json')) for k in d.CLASSES})
    req(rhash==c['private_manifests_digest'],'private custody manifest digest')
    root=job/'normal_rgb_only'
    # Check names of class role directories only; never enumerate or open any sample/image path.
    req({p.name for p in root.iterdir()}==set(d.CLASSES),'unexpected dataset class directories')
    req(all({p.name for p in (root/k).iterdir()}=={'train','val'} for k in d.CLASSES),'root is not closed normal-only')
    registry=set();count=0;bcount=0;categories=[];area_ok=0
    for k in d.CLASSES:
        cd=fit/k;seal=read(cd/'sealed-preparatory.json')
        req(seal['status']=='SEALED_PREPARATORY_NORMAL_ONLY' and seal['contract_digest']==digest(c) and seal['public_summary']==f['classes'][k],'class binding')
        for path,h in seal['artifacts'].items():
            p=cd/path;req(p.resolve().is_relative_to(cd.resolve()) and p.is_file() and not p.is_symlink() and sha(p)==h,'sealed artifact changed');count+=1
        for phase,(hh,ww) in zip(d.PHASES,((32,32),(32,31),(31,32),(31,31)),strict=True):
            p=cd/'bank'/(phase+'.npy');v=np.load(p,mmap_mode='r',allow_pickle=False)
            req(v.shape==(18,6,hh,ww,768) and v.dtype==np.float16,'bank header')
            bcount+=1;del v
        rec=read(cd/'normal-identities.private.json');m=read(job/(k+'.normal-private.json'));summary=read(cd/'item-statistics.private.json')
        expected={v:{x['id']:[x['lights'][str(i)] for i in range(6)] for x in m['rows'][v].values()} for v in ('train','val')}
        req(rec['records']==expected and set(rec['records'])=={'train','val'},'identity role mismatch')
        for role in expected:
            for hs in expected[role].values():
                key=digest(sorted(hs));req(key not in registry,'cross-normal duplication');registry.add(key)
        fixed=d.split(k,[int(i) for i in m['rows']['train']],[int(i) for i in m['rows']['val']])
        pick={r:[m['rows']['train' if r=='reference' else 'val'][str(i)]['id'] for i in ids] for r,ids in fixed.items()}
        req(pick==rec['roles'] and set(pick)=={'reference','calibration','development'} and list(map(len,(pick['reference'],pick['calibration'],pick['development'])))==[18,50,50],'split')
        req(all(summary[key]==f['classes'][k][key] for key in ('gammas','cuts','design')) and summary['design']['category']==k,'category metadata')
        req(set(summary['cuts'])==set(d.METHODS) and all(math.isfinite(x) for x in summary['cuts'].values()),'cut')
        req(set(summary['gammas'])==set(d.PHASES) and all(math.isfinite(x) and x>=0 for x in summary['gammas'].values()),'gamma')
        for method in d.METHODS:
            vals=summary['calibration_item_p99'][method]
            req(len(vals)==50 and sorted(vals)[47]==summary['cuts'][method],'higher P95')
        for field in ('calibration_alarm_pixels','development_alarm_pixels'):
            req(summary[field]['A6']==summary[field]['P12'] and len(summary[field]['A6'])==50,'P12 area');area_ok+=50
        categories.append(k)
    req(bcount==40 and len(registry)==11000 and len(categories)==10 and area_ok==1000,'cardinalities')
    mirror=sum('mirror' in a['comparison'] for a in extract['archives']);official=len(extract['archives'])-mirror
    req(mirror==8 and official==2 and extract['raw_whole_archive_hashes_match']==10,'actual provenance counts')
    probe=read(fit/'normal-resource-probe.json')
    req('PREPARATORY' in probe['status'],'resource fixture provenance')
    result=dict(status='PASS_EXISTING_PREPARATORY_ARTIFACT_COMPATIBILITY_AUDIT_FORMAL_GATES_BLOCKED',
        protocol_code=code,verified_artifact_hashes=count,verified_bank_headers=bcount,verified_normal_identity_groups=len(registry),verified_normal_reference_calibration_development=[180,500,500],verified_p12_A6_same_area_items=area_ok,
        categories_with_design_gammas_cuts=len(categories),public_actual_reads=0,private_actual_reads=0,normal_image_payload_reads_this_audit=0,
        no_new_cuda_or_prediction_or_scoring=True,existing_guard=guard,formal_receipt_created=False,
        required_formal_fields={
           'protocol_commit':'existing immutable code pin checked',
           'categories_design_gammas_cuts':'all ten verified against exact existing per-class normal stats',
           'normal_artifacts_and_bank_hashes':'73 actual current exact fingerprints checked; preserve original failure and source provenance; reviewed mapping/export required',
           'identity_fingerprints':'11000 unique normal six-digest sets recomputed in memory; do not publish list',
           'state_id_and_dataset_path_digest':'bind real isolated formal state and exact canonical root at reviewed handoff; do not substitute this audit for receipt',
           'release_digest_and_public_test_exposure':'not established for formal evaluation; eight mirror hashes pinned, two independent official-source retrieval copies, no publisher equality proof for eight; unknown label exposure remains disclosure',
           'max_seconds_remaining_seconds':'needs reviewed prospective formal capacity budget; never copy stale preparatory timing',
           'normal_sha256_and_committed_receipt':'absent, not constructed by this audit'},
        normal_root_role_names='train,val only, names inspected, no sample files enumerated',
        source_status=dict(pinned_mirror_archives=mirror,independent_official_source_copies=official,prior_published_author_sha_equality_proven=False,google_drive_metadata_session='no existing authenticated API connector discovered; not attempted'),
        scoring_blocker='official ADEval zero-cut nonfinite remains; separate synthetic boundary characterization, no production patch',
        handoff_proposal='If provenance/score review and project-owner authorization later clear, explicitly review a normal-only adapter that independently verifies these exact artifacts and reconstructs formal field mapping in a fresh authorized state. Separate public RGB then labels per frozen gates; do not rename or fabricate present manifests. No new experiment run authorized here.')
    with o.out.open('x',encoding='utf-8',newline='\n') as f:json.dump(result,f,sort_keys=True,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps(result,sort_keys=True,indent=2,allow_nan=False))
if __name__=='__main__':main()
