"""Statistical auditor for already sealed aggregate class/draw outputs. Never loads score maps, images, masks or an identity key, never calls the scorer. Returns only aggregate audit counts and commitments."""
import hashlib, json, math, os, sys
from collections import Counter
from pathlib import Path
import numpy as np
CL=('Bird','Car','Cube','Dice','Doll','Holder','Motor','Ring','Teapot','Tube');M=('A','B','P','C20','R20','B40')
CS=(('C20','B'),('C20','B40'),('C20','R20'),('C20','P'),('P','A'))
def ck(x,m):
    if not x:raise ValueError(m)
def sha(b):return hashlib.sha256(b).hexdigest()
def path(n):
    p=Path(n);ck(p.resolve(strict=True)==p and not p.is_symlink() and os.statvfs(p).f_flag&os.ST_RDONLY,'unsealed input');return p
def get(n,h=None):
    b=path(n).read_bytes();ck(h is None or sha(b)==h,'input commitment')
    def pairs(v):ck(len(v)==len(dict(v)),'duplicate field');return dict(v)
    return json.loads(b,object_pairs_hook=pairs)
def mean(v):
    v=list(v);return math.fsum(v)/len(v)
def maybe(x):return float(x) if math.isfinite(x) else None
def q(vals,ps):
    if not all(math.isfinite(x) for x in vals):return None
    arr=sorted(float(x)for x in vals);r=[]
    for p in ps:
        at=(len(arr)-1)*p;i=math.floor(at);j=math.ceil(at);r.append(arr[i]+(at-i)*(arr[j]-arr[i]))
    return r
def same(x,y):
    if isinstance(x,dict):return type(y) is dict and set(x)==set(y) and all(same(x[k],y[k])for k in x)
    if isinstance(x,(tuple,list)):return type(y) is list and len(y)==len(x) and all(same(a,b)for a,b in zip(x,y))
    if x is None:return y is None
    if isinstance(x,(bool,str)):return type(x) is type(y) and x==y
    return type(y)in (float,int) and math.isclose(float(x),y,abs_tol=5e-12,rel_tol=0)
def macros(xs):return [mean(x[i] for x in xs)for i in range(len(xs[0]))]
def contrast(rows,adj,control=None):
    mac=macros(rows);obs=[a[0]for a in rows]
    vals={'point_pp':maybe(mac[0]),'ordinary95':q(mac[1:],(.025,.975)),'adjusted97_5':q(mac[1:],(.0125,.9875))if adj else None,
          'per_class_pp':{c:maybe(p)for c,p in zip(CL,obs)},'positive_classes':sum(int(p>0)for p in obs)if all(math.isfinite(x)for x in obs)else None,
          'leave_one_pp':{c:maybe(mean([p for j,p in enumerate(obs)if j!=i]))for i,c in enumerate(CL)}}
    if control is not None:
        if not adj:vals['verdict']='DESCRIPTIVE'
        elif any(vals[k] is None for k in ('adjusted97_5','point_pp','positive_classes')):vals['verdict']='INCONCLUSIVE_UNDEFINED'
        else:
            lb=vals['adjusted97_5'][0];vals['criteria']=({'point_at_least_0.20':vals['point_pp']>=.2,'adjusted_lower_positive':lb>0,'seven_positive_classes':vals['positive_classes']>=7} if control=='B'else {'adjusted_lower_above_minus_0.20':lb>-.2})
            vals['verdict']='PASS'if all(vals['criteria'].values())else'NOT_MET'
    return vals
def summarize(d,av):
    result={'masks':{},'difference_in_differences':{}}
    for z in av:
        ar=d[z];mm={};pc={}
        for m in M:
            row=macros([ar[c,m]for c in CL]);mm[m]={'AP':maybe(row[0]),'ordinary95':q(row[1:],(.025,.975))}
        for j,(l,r)in enumerate(CS):
            xs=[(ar[c,l]-ar[c,r])*100 for c in CL];pc[l+'-'+r]=contrast(xs,j<2,r)
        result['masks'][z]={'macro_methods':mm,'paired_contrasts':pc}
    if len(av)==2:
        for l,r in CS[:2]:
            xs=[100*((d['N'][c,l]-d['N'][c,r])-(d['H'][c,l]-d['H'][c,r]))for c in CL]
            result['difference_in_differences']['('+l+'-'+r+')N-('+l+'-'+r+')H']=contrast(xs,True)
    else:result['difference_in_differences']={'status':'NA_ONLY_ONE_TEN_CLASS_MASK_VERIFIED'}
    return result
def frac(a,b):return a/b if b else None
def check_point(p,rec,identity,weights,method,auc):
    z=p['risk'];n,id0=identity['normal']+identity['abnormal'],identity['normal'];nv=rec['views'];geom=224*224;pos=rec['positive']
    ck(p['method']==method and weights==p['weight_sha256'] and math.isfinite(p['cut']),'row role and cut')
    ck(z['positive']==pos and z['regions']==rec['regions'] and z['tiny_regions']==rec['tiny'] and z['normal_objects']==id0 and z['normal_bg']==id0*12*geom and z['abnormal_bg']==(n-id0)*12*geom-pos and nv==n*12,'population evidence')
    ck(z['normal_fp']+z['abnormal_fp']==z['fp'] and z['normal_alarm_pixels']==z['normal_fp'] and z['fp']<=z['normal_bg']+z['abnormal_bg'] and 0<=z['tp']<=pos and 0<=z['normal_alarm_objects']<=id0 and z['normal_alarm_objects']<=z['alarm_objects']<=n and z['normal_domains']<=z['alarm_domains'] and z['detected_tiny']<=z['detected_regions']<=rec['regions'] and z['detected_tiny']<=rec['tiny'],'alarm population algebra')
    for k,a,b in [('fixed_recall','tp','positive'),('normal_bg_fpr','normal_fp','normal_bg'),('abnormal_bg_fpr','abnormal_fp','abnormal_bg'),('PRO','pro_sum','regions'),('tiny_PRO','tiny_sum','tiny_regions'),('region_recall','detected_regions','regions'),('tiny_region_recall','detected_tiny','tiny_regions'),('normal_object_alarm_rate','normal_alarm_objects','normal_objects')]:
        ck(same(frac(z[a],z[b]),z[k]),'fixed threshold denominator')
    rr=p['near'];ck([(v['target'],v['radius'])for v in rr]==[(q,r)for q in (.5,.75,.9)for r in (7,14)],'near ordering')
    for a,b in zip(rr[::2],rr[1::2]):
        ck(a['cut']==b['cut'] and a['actual_recall']==b['actual_recall'] and a['denominator']<=b['denominator'],'near paired gate')
        for t in (a,b):ck(0<=t['fp']<=t['denominator'] and same(frac(t['fp'],t['denominator'])if t['cut'] is not None else None,t['near_fpr']) and (t['actual_recall'] is None or t['actual_recall']+1e-15>=t['target']),'near threshold denominator')
    for k in ('AUPRO30','AUPRO05'):
        e=p[k];status=e['status'];ok=e['value'] is not None and math.isfinite(e['value'])
        ck((ok and ((k=='AUPRO30'and status=='VERIFIED')or(k=='AUPRO05'and status=='VERIFIED_HISTOGRAM_INTEGRAL')))or(not ok and e['value'] is None and status in ('BLOCKED','BLOCKED_IMPLEMENTATION','UNDEFINED','UNDEFINED_OFFICIAL_NAN')and ('reason' in e or 'correction_site'in e)),'AUPRO official/NA')
        auc[k+':'+status]+=1
    # The following depend only on scores and shared image-level labels, not on selected H/N masks.
    return [p['cut'],z['tp']+z['fp'],z['normal_fp'],z['normal_bg'],z['normal_domains'],z['normal_alarm_objects'],z['alarm_objects'],z['alarm_domains']]
def audit():
    pins=get('/input/review-pins.json');result=get('/input/results.json',pins['results_sha256']);pack=get('/input/pack.json',pins['pack_sha256'])
    av=result['available'];ck(av==pack['available']and av in (['H'],['N'],['H','N']) and result['seed']==420232 and result['ordinary_rows']==10000 and result['point_rows']==1 and result['attempt']==1 and result['new_model_calls']==0 and result['original_score_attempts']==0,'formal claim/statistics')
    ck(result['weight_sha256']==pack['weight_sha256'] and set(result['P_A_area'])==set(CL),'bootstrap identity')
    flat={};d={};ps={};au=Counter();num=0
    for z in av:
        d[z]={}
        for c in CL:
            rec=pack['classes'][c][z];pop=result['populations'][z][c];idp=pack['identity'][c]
            ck(all(pop[k]==rec[k]for k in ('regions','views','positive','tiny','empty_views'))and pop['normal']==idp['normal'] and pop['abnormal']==idp['abnormal'] and pop['n']==rec['objects'],'population vs independent thresholdless')
            for m in M:
                stem=c+'-'+z+'-'+m;f=path('/draws/'+stem+'.npy');bs=f.read_bytes();h=sha(bs);flat[stem+'.npy']=h
                point=get('/points/'+stem+'.json');ck((c,z,m)==(point['category'],point['scope'],point['method'])and point['draw_sha256']==h,'row identity')
                vals=np.load(f,allow_pickle=False);ck(vals.shape==(10001,)and vals.dtype==np.dtype('<f8')and not np.isinf(vals).any() and np.all((vals[np.isfinite(vals)]>=0)&(vals[np.isfinite(vals)]<=1+1e-12)) and same(maybe(vals[0]),point['AP']),'bootstrap AP vector')
                d[z][c,m]=vals;ps[c,m,z]=check_point(point,rec,idp,pack['weight_sha256'][c],m,au);num+=1
    ck(result['draws_sha256']==flat,'draw manifest')
    ck(same(summarize(d,av),result['summary']),'all masked and DID statistics')
    area_mismatch=[]
    for c in CL:
        r=result['P_A_area'][c];ck(r['objects']==(69 if c=='Holder'else 70) and r['matches']<=r['objects'] and r['A_alarm_pixels']==ps[c,'A',av[0]][1] and r['P_alarm_pixels']==ps[c,'P',av[0]][1] and (r['matches']==r['objects'])==(r['max_abs_pixel_delta']==0) and r['status']==('PASS' if r['matches']==r['objects']else'FAIL_NOT_FIXED_ITEM_AREA'),'P/A area audit')
        if r['matches']!=r['objects']:area_mismatch.append(c)
        if len(av)==2:
            for m in M:ck(ps[c,m,'H']==ps[c,m,'N'],'fixed-score/label invariant across H/N')
            z=pack['difference'][c];o=result['mask_comparison'][c];ck(all(z[a]==o[b]for a,b in [('intersection','intersection'),('union','union'),('H_only','H_only'),('N_only','N_only'),('different','symmetric_difference'),('empty_to_nonempty','empty_H_nonempty_N'),('nonempty_to_empty','empty_N_nonempty_H'),('different_views','different_views'),('tiny_N_minus_H','tiny_delta_N_minus_H')]),'H/N independent intersections')
    return {'schema':'task023a-independent-sealed-statistics-v1','status':'PASS','scope':av,'classes':10,'score_draw_vectors':num,'shared_paired_replicates_per_vector':10000,'weight_commits_confirmed':10,'macro_method_intervals':6*len(av),'contrasts':5*len(av),'paired_DID':2 if len(av)==2 else 0,'P_A_nonmatching_classes':area_mismatch,'auc_statuses':dict(au),'independent_statistic_algorithm':'math.fsum + sorted linear order statistics; rigid class/method/draw join','paired_results_sha256':pins['results_sha256'],'pack_receipt_sha256':pins['pack_sha256'],'score_terminal_sha256':pins['terminal_sha256'],'reviewer_sha256':sha(Path(__file__).read_bytes()),'new_scores':0,'source_or_prediction_arrays_opened':0}
def toy():
    rng=np.random.default_rng(3);a={z:{(c,m):rng.random(81) for c in CL for m in M}for z in ('H','N')};r=summarize(a,['H','N'])
    for i in range(2):
        base=CS[i][1];k='(C20-'+base+')N-(C20-'+base+')H';exp=np.mean([100*((a['N'][c,'C20']-a['N'][c,base])-(a['H'][c,'C20']-a['H'][c,base]))for c in CL],axis=0)
        ck(same(np.quantile(exp[1:],[.0125,.9875]).tolist(),r['difference_in_differences'][k]['adjusted97_5']),'DID toy')
    a['N']['Bird','B'][3]=np.nan;ck(summarize(a,['N'])['masks']['N']['paired_contrasts']['C20-B']['ordinary95'] is None,'missingness')
    return {'status':'PASS','real_inputs':0,'cases':['paired_H_N_gap_shared_rows','fixed_quantile_boundaries','undefined_no_drop'],'script_sha256':sha(Path(__file__).read_bytes())}
if __name__=='__main__':
    try:
        ck(sys.argv[1:]in (['--self-test'],['--admitted-statistics-only']),'role')
        print(json.dumps(toy() if sys.argv[1]=='--self-test'else audit(),sort_keys=True,separators=(',',':'),allow_nan=False))
    except Exception as e:
        print(json.dumps({'status':'STOP_RETAIN_RESULTS','reason':str(e)if type(e)is ValueError and str(e)in ('population evidence','alarm population algebra','fixed threshold denominator','near paired gate','near threshold denominator','AUPRO official/NA','draw manifest','all masked and DID statistics','P/A area audit','H/N independent intersections','fixed-score/label invariant across H/N','bootstrap identity','formal claim/statistics','bootstrap AP vector','population vs independent thresholdless','row identity')else type(e).__name__}));sys.exit(1)
