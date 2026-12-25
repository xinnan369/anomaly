"""Recheck the TASK-023 normal freeze without Torch, inference, seen data, labels or raw RGB.

Accept only independently pinned, normal-only private handoff/job inputs and the original
task checkout. Re-read the 480 private normal banks as opaque bytes. Output contains
class aggregates, public seals and an explicitly normal-only space extrapolation; no IDs.
"""
import argparse, hashlib, json, math, os, re
from pathlib import Path
import numpy as np

def check(x,msg):
    if not x:raise ValueError(msg)
def rs(p):
    return json.loads(Path(p).read_bytes())
def sha(p):
    with Path(p).open('rb') as fh:return hashlib.file_digest(fh,'sha256').hexdigest()
def dh(s):return hashlib.sha256(s.encode('utf-8')).hexdigest()
def local(s):
    if os.name=='nt' and re.match(r'^/mnt/[a-z]/',s):return Path(s[5]+':/'+s[7:])
    return Path(s)
def run(repo,jobfile,jhash,handoff,hhash):
    check(sha(jobfile)==jhash and sha(handoff)==hhash,'independent input seal mismatch')
    job=rs(jobfile);signed=rs(handoff)['normal_catalogs'];cfg=rs(repo/'results/backbones_baselines/protocol.json')
    roles=('fit','calibration','development');names=('probe',*roles);short=dict(probe='probe',fit='fit',calibration='cal',development='dev')
    classes=cfg['classes'];rel=cfg['release'];p=rs(repo/'results/backbones_baselines/producer.json')['producer_commit_sha']
    check(set(job)=={'schema','model_source','weight','private_root','normal_catalogs','exclusive_resource_window','asset_approval_scope'} and job['normal_catalogs']==signed and set(signed)==set(roles),'normal-only job/handoff scope')
    state=local(job['private_root']);check(state.name=='task023-s-reg4-seen-v1','namespace')
    f=rs(state/'freeze.json');anchor=rs(state/'normal-freeze.public.json')
    check(set(anchor)=={'schema','release','producer_commit_sha','verdict','freeze_sha256','private_state_root_sha256','receipt_sha256','seen_inputs_opened','existing_test_attempts'} and anchor['freeze_sha256']==sha(state/'freeze.json') and anchor['private_state_root_sha256']==dh(job['private_root']) and anchor['release']==rel and anchor['producer_commit_sha']==p and anchor['verdict']=='PASS' and anchor['seen_inputs_opened'] is False and anchor['existing_test_attempts']==0,'public freeze envelope')
    check(f['normal_gates']==f['resource_probe']=='PASS' and f['producer_commit_sha']==p and f['schema']=='task023-scoring-freeze-v1' and f['backbone']==cfg['model'] and f['geometry']==[12,224,224] and set(f['receipts'])==set(short.values()),'private freeze')
    check(not any((state/k).exists() for k in ('prediction','score','labels-pack')),'this audit is scoped to the pre-seen normal milestone')
    sizes={r:{} for r in roles};specs={r:{} for r in roles};class_bytes={c:0 for c in classes};sets={};rec={};commitments=set(); slots={}
    for r in roles:
        z=signed[r];check(set(z)=={'root','sha256','proof','proof_sha256'},'role descriptor')
        root=local(z['root']);proof=local(z['proof']);cat=root/'catalog.json'
        check(sha(proof)==z['proof_sha256'] and sha(cat)==z['sha256'],'role catalog/proof bytes')
        pf=rs(proof);cc=rs(cat)
        check(pf['schema']=='task023-role-proof-v1' and pf['role']==r and pf['normal_role'] is True and cc['role']==r and cc['schema']=='task023-role-catalog-v1' and cc['release']==pf['release']==rel and pf['catalog_sha256']==z['sha256'] and pf['authority_manifest_sha256']==cc['source_manifest_sha256'] and set(cc['classes'])==set(classes),'attested normal role')
        commitments.add(pf['task_key_commitment_sha256']);ss=set();count=0
        for c in classes:
            e=cc['classes'][c];ids=e['ids'];groups=e['frames'];n=18 if r=='fit' else (5 if r=='development' and c=='Dice' else 6)
            check(len(ids)==len(set(ids))==len(groups)==n,'normal cohort')
            specs[r][c]=ids;sizes[r][c]=n
            for ident,frames in zip(ids,groups):
                check(ident not in ss and len(frames)==12,'role identity/view count');ss.add(ident)
                for v,lamps in enumerate(frames):
                    check(len(lamps)==10,'ten lamps')
                    for i,x in enumerate(lamps,1):
                        check(x['category']==c and x['opaque_id']==ident and x['view_index']==v and x['lamp']==i and x['bytes']>24,'normal slot coordinate')
                        class_bytes[c]+=x['bytes'];count+=1
        check(count==pf['slot_count'],'role slots');slots[r]=count;sets[r]=ss
    check(len(commitments)==1 and sum(map(len,sets.values()))==len(set.union(*sets.values()))==299 and slots=={'fit':21600,'calibration':7200,'development':7080},'normal roles must be disjoint and complete')
    resources={};counts={'probe':(200,800),'fit':(21600,86400),'calibration':(7200,28800),'development':(7080,28320)}
    for n in names:
        key=short[n];item=f['receipts'][key];role='fit' if n=='probe' else n;path=state/n/'receipt.json'
        check(set(item)=={'path','sha256'} and item['path']==n+'/receipt.json' and sha(path)==item['sha256']==anchor['receipt_sha256'][key],'original receipt bytes: '+n)
        z=rs(path);a=rs(state/n/'attempt.json');check(a['once'] is True and a['stage']==n and not (state/n/'failure.json').exists(),'stage attempt/failure: '+n)
        for e in (a,z):
            check(e['producer_commit_sha']==p and e['job_sha256']==jhash and e['catalog_sha256']==signed[role]['sha256'] and e['task_key_commitment_sha256'] in commitments and e['identity_checksums']==sorted(dh(x) for x in sets[role]),'stage provenance: '+n)
        check(z['verdict']=='PASS','gate '+n);rec[n]=z
        t=z['resources'];check((t['rgb_decodes'],t['physical_query_or_bank_encodings'])==counts[n] and t['online_speed_claim'] is False,'physical count '+n)
        resources[n]={k:t[k] for k in ('wall_s','rgb_decodes','physical_query_or_bank_encodings','peak_cuda_allocated_bytes','peak_observed_rss_bytes','online_speed_claim')}
    shape={'O':(32,32),'H':(32,31),'V':(31,32),'D':(31,31)};banks=0;stored=0;payload=0
    cal=rec['calibration'];dev=rec['development'];ww=np.random.SeedSequence(cfg['risk_seed']).spawn(len(classes));dist={'area':[],'objects':[]};rows=[];dom={'C20':0,'P':0}
    for c,child in zip(classes,ww):
        ip=state/'fit'/c/'fit.json';fit=rs(ip);fs=rec['fit']['classes'][c]
        check(sha(ip)==fs['sha256'] and fit['role']=='fit' and fit['ids']==specs['fit'][c] and sorted(map(int,fit['views']))==list(range(12)),'class fit seal')
        old=rs(repo/('results/complementary_phases/normal-v1/fit/'+c+'.json'));chg=[]
        for j in range(12):
            arm=fit['views'][str(j)];bp=old[str(j)]['C']['pairs']
            diff=5-len({tuple(x) for x in arm['pairs']} & {tuple(x) for x in bp});check(diff==arm['n_pairs_changed_vs_B'] and len(arm['pairs'])==len(bp)==5,'pair reconciliation');chg.append(diff)
            check(set(arm['bank'])==set(shape),'four phases')
            for ph,(hh,wwid) in shape.items():
                bank=arm['bank'][ph];path=c+'/'+f'{j:02d}-{ph}.npy';file=state/'fit'/path;dims=[18,10,hh,wwid,384]
                check(bank['path']==path and bank['shape']==dims and bank['phase']==ph and bank['view']==j and bank['role']=='fit' and bank['category']==c and bank['producer_commit_sha']==p and bank['weight_sha256']==cfg['weight_sha256'] and math.isfinite(bank['gamma']) and bank['gamma']>0 and not file.is_symlink(),'bank type')
                with file.open('rb') as g:
                    check(np.lib.format.read_magic(g)==(1,0),'NPY format')
                    shp,fort,dt=np.lib.format.read_array_header_1_0(g)
                    check(tuple(dims)==shp and not fort and dt==np.dtype('<f2') and file.stat().st_size==g.tell()+2*math.prod(dims),'bank storage header')
                check(sha(file)==bank['sha256'],'bank byte hash');banks+=1;stored+=file.stat().st_size;payload+=2*math.prod(dims)
        check(sum(chg)==fs['changed_pairs'] and sum(x>0 for x in chg)==fs['changed_views'],'class pairing totals')
        cuts={m:float(cal['classes'][c]['cuts'][m]) for m in ('A','Bcal','P','C20','R20','B40')}
        check(cuts==f['cuts'][c] and cuts['A']==cuts['P'] and all(math.isfinite(v) for v in cuts.values()),'sealed calibration cuts')
        stats=dev['classes'][c]['risk'];n=sizes['development'][c];a,b=stats['C20'],stats['P'];check(len(a)==len(b)==n,'dev n')
        for s in (a,b):
            check(all(q['pixels']==12*224*224 and q['objects'] in (0,1) and 0<=q['area']<=q['pixels'] and 0<=q['domains']<=q['area'] for q in s),'dev denominators')
        w=np.random.Generator(np.random.PCG64(child)).multinomial(n,np.full(n,1/n),cfg['draws'])
        classout={}
        for m in ('area','objects'):
            dif=np.asarray([(u[m]-v[m])/(u['pixels'] if m=='area' else 1) for u,v in zip(a,b)],np.float64)
            vals=np.r_[100*np.mean(dif),100*(w@dif)/n];classout[m]=float(vals[0]);dist[m].append(vals)
        row={'class':c,'fit_objects':len(fit['ids']),'calibration_objects':sizes['calibration'][c],'development_objects':n,'paired_lamps_changed_of_60':sum(chg),'views_with_pair_changes_of_12':sum(x>0 for x in chg),'evaluated_normal_pixels':sum(q['pixels'] for q in a),'C20_minus_P_area_pp':classout['area'],'C20_minus_P_alarmed_objects_pp':classout['objects']}
        for method,s in [('C20',a),('P',b)]:
            for field,title in [('domains','domains'),('area','alarm_pixels'),('objects','alarmed_objects')]:row[method+'_'+title]=sum(q[field] for q in s)
            dom[method]+=row[method+'_domains']
        rows.append(row)
    check(banks==480 and payload==rec['probe']['bank_bytes'],'full bank count and payload')
    rul=dev['decision'];ci={}
    for k,z in dist.items():
        v=np.mean(z,axis=0);ci[k]=[float(v[0]),*map(float,np.quantile(v[1:],[.025,.975],method='linear'))]
        check(np.allclose(ci[k],rul[k],rtol=0,atol=1e-12),'paired bootstrap '+k)
    check(dom==rul['domains'] and 10*dom['C20']<=11*dom['P'] and ci['area'][2]<=.10 and ci['objects'][2]<=5.00 and rul['verdict']=='PASS','independent normal gates')
    audit=dict(schema='task023-normal-gate-audit-v1',producer_commit_sha=p,release=rel,source_kind='Measured ViT-S/14-reg4 normal-only probe, fit, calibration and development; not an abnormal/seen performance result.',normal_stage_status={n:'PASS' for n in names},normal_key_and_role_binding={'same_private_key_commitment':True,'normal_populations_pairwise_disjoint':True,'specimens':{r:len(sets[r]) for r in roles},'verified_normal_slots':slots,'probe_reuses_only_fit':True},private_freeze_sha256=anchor['freeze_sha256'],private_stage_receipt_sha256=anchor['receipt_sha256'],bank_audit=dict(classes=10,class_fit_file_hashes_verified=10,views_per_class=12,phases_per_view=4,full_bank_files_independently_rehashed=banks,fp16_payload_bytes=payload,physical_bytes_including_numpy_headers=stored,all_480_shape_dtype_model_producer_and_gamma_checks=True,calibration_cut_sets_matched_to_freeze=10),fit_pairing_vs_historical_B=dict(changed_pair_positions_of_600=sum(q['paired_lamps_changed_of_60'] for q in rows),changed_class_views_of_120=sum(q['views_with_pair_changes_of_12'] for q in rows)),normal_development=dict(classes=10,objects=59,paired_within_class_replicates=cfg['draws'],seed=cfg['risk_seed'],interval='two-sided ordinary 95%; P and C20 on the same normal specimens, classes equally weighted',C20_domains=dom['C20'],P_domains=dom['P'],C20_to_P_domains_ratio=dom['C20']/dom['P'],C20_minus_P_area_percentage_points=ci['area'],C20_minus_P_alarmed_object_percentage_points=ci['objects'],limits={'domains_ratio_max':1.10,'area_difference_upper_pp_max':.10,'alarmed_object_difference_upper_pp_max':5.0},verdict='PASS'),stage_resources=resources,seen_prediction_or_scoring_at_freeze='NOT_RUN; no prediction/labels-pack/score directory in this run; private normal job enumerates normal roles only.',primary_effects='NOT_ESTIMATED',retained_baseline='P',audit_did_not_open_raw_RGB_masks_or_test_indexes=True)
    planned=math.ceil(sum(class_bytes[c]*(69 if c=='Holder' else 70)/sum(sizes[r][c] for r in roles) for c in classes))
    plan=dict(normal_slot_bytes=sum(class_bytes.values()),estimated_one_full_seen_RGB_copy_bytes=planned,estimated_two_copies_bytes=2*planned,forecast_is_not_measurement=True,source_of_forecast='per-class mean bytes/normal slot, reweighted to preregistered class sizes, no seen input queried',six_prediction_maps_bytes=rec['probe']['seen_maps_bytes'],fused_boolean_masks_bytes=699*12*224*224)
    return dict(audit=audit,class_rows=rows,normal_only_capacity_forecast=plan)
def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--repo',type=Path,required=True);a.add_argument('--job',type=Path,required=True);a.add_argument('--job-sha256',required=True);a.add_argument('--handoff',type=Path,required=True);a.add_argument('--handoff-sha256',required=True);v=a.parse_args()
    print(json.dumps(run(v.repo,v.job,v.job_sha256,v.handoff,v.handoff_sha256),allow_nan=False,sort_keys=True))
if __name__=='__main__':main()
