"""Normalize the *pinned public* artifacts. No private tables, predictions or re-fitting.
Usage: python tools/task024/prepare_figures.py --snapshots DIR [--root REPO]
DIR contains one tree per full commit; each tree mirrors its repository paths.
The CSV manifest authenticates the exact bytes; offline plots need only D/data.
"""
from pathlib import Path
import argparse, csv, hashlib, json, statistics, math
ap=argparse.ArgumentParser(description=__doc__)
ap.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[2])
ap.add_argument('--snapshots',type=Path,required=True)
ap.add_argument('--aliases',action='store_true',help='Inputs are exact frozen blobs named by manifest alias, rather than repository paths')
args=ap.parse_args()
root=args.root; out=root/'results/task024/D'; data=out/'data';data.mkdir(parents=True,exist_ok=True)
def rows(p): return list(csv.DictReader(p.read_text(encoding='utf-8-sig').splitlines()))
manifest=rows(out/'source-manifest.csv'); paths={}
for s in manifest:
 path=(args.snapshots/s['alias'] if args.aliases else args.snapshots/s['commit']/s['path'])
 b=path.read_bytes()
 assert len(b)==int(s['bytes']) and hashlib.sha256(b).hexdigest()==s['sha256'],s['path']
 paths[s['alias']]=path
def tab(a):return rows(paths[a])
def js(a):return json.loads(paths[a].read_text(encoding='utf-8-sig'))
def export(fname,cols,vals):
 with (data/fname).open('w',encoding='utf-8',newline='') as f:
  q=csv.writer(f,lineterminator='\n');q.writerow(cols);q.writerows(vals)
vbm=js('vbmacro.json');sm=tab('macro-methods.csv'); eye=js('eye.json'); timing=js('timings.json')
order=['A','B','P','R20','C20','B40']; eyemap=dict(zip(order,['A6','B12','P12','R12','C12','B24']))
datasets=['VICAD-B-H','VICAD-S-H','VICAD-S-N','Eyecandies']
def small(m,mask):return next(r for r in sm if r['mask']==mask and r['method']==m)
def methods():
 v=[]
 for cohort in datasets:
  for idx,m in enumerate(order):
   n=([6,12,12,12,12,24] if cohort=='Eyecandies' else [10,20,20,20,20,40])[idx];name=eyemap[m] if cohort=='Eyecandies' else m
   if cohort=='Eyecandies': p=eye['aggregate_metrics']['equal_class_macro'][name]['AP']['equal_class_mean']
   elif cohort=='VICAD-B-H':p=vbm[m+'/AP'][0]
   else:p=float(small(m,cohort[-1])['AP'])
   v.append([cohort,name,m,n,p*100])
 return v
ablation=methods();export('method-ap.csv',['cohort','display_method','canonical','encodings_per_view','pixel_ap_pct'],ablation)
t=[]
for cohort,m,mcanon,n,p in ablation:
 if cohort!='VICAD-B-H' or m not in timing['overall']:continue
 rec=timing['overall'][m]
 t.append([m,n,p,rec['mean_seconds'],rec['median_seconds'],rec['p95_seconds']])
export('efficiency.csv',['method','encodings_per_view','historical_vb_h_ap_pct','seconds_equal_class_mean','object_median_s','object_p95_s'],t)
vc=tab('contrasts-and-did.csv');ec=eye['main']['contrasts_pp'];bc=tab('ap_effect_macro.csv')
effects=[]
def fnum(x):return float(x) if x not in ('',None) else ''
def add(co,m,p,lo,hi,al,ah,level,pos):
 effects.append([co,m,float(p),fnum(lo),fnum(hi),fnum(al),fnum(ah),level if al not in ('',None) else '',pos])
for r in bc:
 add(datasets[0],r['contrast'],r['delta_pp'],r['ordinary_lo_pp'],r['ordinary_hi_pp'],r['adjusted_lo_pp'],r['adjusted_hi_pp'],97.5 if r['contrast']=='P-A' else 99.16666666666667,r['positive'])
for r in vc:
 fam=r['family']; add('VICAD-S-'+fam if fam in ('H','N') else 'DID N-H',r['contrast'],r['point_pp'],r['ordinary95_lo'],r['ordinary95_hi'],r['adjusted97_5_lo'],r['adjusted97_5_hi'],97.5,r['positive_classes'])
for c,m in [('C12-B12','C20-B'),('C12-B24','C20-B40'),('C12-R12','C20-R20'),('P12-A6','P-A')]:
 z=ec[c]; adj=(z['adjusted97_5'] if c in ('C12-B12','C12-B24') else ['',''])
 add('Eyecandies',m,z['point'],*z['ordinary95'],*adj,97.5,z['positive_classes'])
export('ap-effects.csv',['cohort','canonical_contrast','delta_pp','lo95','hi95','adjusted_lo','adjusted_hi','adjusted_nominal_pct','positive_classes'],effects)
cdata=[]
for r in tab('vbap.csv'):
 cdata.append([datasets[0],r['category'],r['C20_AP_pct'],r['C20_minus_B_pp'],'','','class CI not in frozen public table'])
vpoints=tab('class-method-points.csv')
for r in tab('class-deltas-leave-one.csv'):
 if r['family'] not in ('H','N') or r['contrast']!='C20-B':continue
 sr=next(x for x in vpoints if x['category']==r['category'] and x['mask']==r['family'] and x['method']=='C20')
 cdata.append(['VICAD-S-'+r['family'],r['category'],100*float(sr['AP']),r['category_pp'],'','','class CI not in frozen public table'])
for cat,r in ec['C12-B12']['by_class'].items():
 cdata.append(['Eyecandies',cat,100*eye['aggregate_metrics']['by_class'][cat]['methods']['C12']['ap_fraction'],r['point'],*r['ordinary95'],'paired within-class ordinary 95%; not family-adjusted'])
export('class-ap-effects.csv',['cohort','category','candidate_ap_pct','delta_vs_samebudget_pp','lo95','hi95','interval_scope'],cdata)
risk=[]
def one(met,cohort,p,name):
 return [cohort,name,met,p]
risk_keys={'AP':'AP','AUPRO30':'AUPRO30','AUPRO05':'AUPRO05','fixed_recall':'fixed_recall','tiny_PRO':'tiny_overlap','normal_bg_fpr':'normal_background_FPR','abnormal_bg_fpr':'abnormal_background_FPR'}
for cohort in datasets:
 for method in order:
  en=eyemap[method]
  if cohort=='VICAD-B-H':
   vr=next(r for r in tab('risk_macro.csv') if r['method']==method)
   vals={k:100*vbm[method+'/'+v][0] for k,v in {'AP':'AP','AUPRO30':'official30','AUPRO05':'pro05','fixed_recall':'recall','tiny_PRO':'tiny'}.items()}
   vals.update(normal_bg_fpr=float(vr['macro_normal_FPR_pct']),abnormal_bg_fpr=float(vr['macro_abnormal_FPR_pct']),normal_alarmed=int(vr['normal_alarmed']),normal_n=int(vr['normal_objects']))
  elif cohort=='Eyecandies':
   z=eye['aggregate_metrics']['equal_class_macro'][en];vals={k:100*z[v]['equal_class_mean'] for k,v in risk_keys.items()}
   # Any-normal-object alarm counts are not a cross-protocol requirement for this figure.
   vals.update(normal_alarmed='',normal_n=eye['cohort']['normal'])
  else:
   s=small(method,cohort[-1]);vv=[r for r in vpoints if r['mask']==cohort[-1] and r['method']==method]
   vals={k:100*float(s[k]) for k in risk_keys};vals.update(normal_alarmed=sum(int(r['normal_alarm_objects']) for r in vv),normal_n=sum(int(r['normal_objects']) for r in vv))
  risk.append([cohort,eyemap[method] if cohort=='Eyecandies' else method,method]+[vals[k] for k in risk_keys]+[vals['normal_alarmed'],vals['normal_n']])
export('risk-and-metrics.csv',['cohort','display_method','canonical']+[k+'_pct' for k in risk_keys]+['normal_alarmed','normal_n'],risk)
pops=tab('populations.csv');over=tab('mask-overlap.csv')
pop=[]
for mask in ['H','N']:
 rr=[r for r in pops if r['mask']==mask]
 pop.append([mask]+[sum(int(x[k]) for x in rr) for k in ['n','normal','abnormal','empty_abnormal_specimens','views','empty_views','positive','regions','tiny']])
assert [p[4] for p in pop]==[68,0]
export('mask-populations.csv',['mask','objects','normal','abnormal','empty_abnormal','views','empty_views','positive_pixels','regions','tiny_regions'],pop)
export('mask-overlap.csv',['H_only','N_only','intersection','empty_H_nonempty_N','empty_N_nonempty_H'],[[sum(int(r[k]) for r in over) for k in ['H_only','N_only','intersection','empty_H_nonempty_N','empty_N_nonempty_H']]])
tr=tab('transfer.csv');nr=js('eyenorm.json')['classes'].values();mech=[]
def trr(stage,scope,metric):return next(r for r in tr if (r['stage'],r['subset'],r['metric'])==(stage,scope,metric))
def mechanism(co,k,p,lo,hi,unit,stage):mech.append([co,k,p,lo,hi,unit,stage])
q=trr('fit','normal','E_C/E_R');v=trr('e3','all','pixel_C20/pixel_R20');d0=next(r for r in effects if r[0]==datasets[0] and r[1]=='C20-R20')
mechanism(datasets[0],'expected_Q_C_over_R',q['point'],'','','ratio','normal fit: 180 objects; ratio of equal-class means')
mechanism(datasets[0],'pixel_MSE_C_over_R',v['point'],v['lo95'],v['hi95'],'ratio','seen evaluation: 699 objects; pixel MSE to full sampling')
mechanism(datasets[0],'AP_C_minus_R',*d0[2:5],'percentage points','seen evaluation: 699 objects')
qr=sum(x['design']['expected_C'] for x in nr)/sum(x['design']['expected_R'] for x in nr);z=eye['main']['ratios_of_equal_class_means']['mse_C12/mse_R12'];z2=ec['C12-R12']
mechanism('Eyecandies','expected_Q_C_over_R',qr,'','','ratio','normal fit: 180 objects; ratio of equal-class means')
mechanism('Eyecandies','pixel_MSE_C_over_R',z['point'],*z['ordinary95'],'ratio','public evaluation: 500 objects; pixel MSE to full sampling')
mechanism('Eyecandies','AP_C_minus_R',z2['point'],*z2['ordinary95'],'percentage points','public evaluation: 500 objects')
export('mechanism.csv',['cohort','measure','point','lo95','hi95','unit','population'],mech)
for co in datasets:
 vals=[r for r in cdata if r[0]==co];p=statistics.mean(float(r[3]) for r in vals)
 assert len(vals)==10 and abs(p-next(r[2] for r in effects if r[:2]==[co,'C20-B']))<1e-9
assert len(ablation)==24 and len(risk)==24 and len(cdata)==40 and len(effects)==21
assert [r[-2] for r in risk if r[1]=='C20']==[178,177,177]
assert math.isclose(qr,.9702217822303458,abs_tol=1e-12)
print('Verified 4 cohorts, 24 method rows, 40 class effects, risk populations and ten-class reconstructions.')

# Geometry and budgets are protocol specifications, not visual estimates.
for needle in ['(0,0),(7,0),(0,7),(7,7)','945','63','224']:
 assert needle in paths['p19.md'].read_text(encoding='utf-8'),needle
assert '15 个完美匹配' in paths['p22.md'].read_text(encoding='utf-8')
export('phase-geometry.csv',['phase','dx_px','dy_px','valid_h','valid_w','patch_px','common_grid','score_readout_px'],[
 [ph,dx,dy,32-int(dy>0),32-int(dx>0),14,63,224] for ph,dx,dy in [('O',0,0),('H',7,0),('V',0,7),('D',7,7)]])
export('matched-allocations.csv',['scope','n_lights','n_pairs','phase_O','phase_H','phase_V','phase_D','candidate_encodes','full_encodes','number_of_possible_matchings','note'],
 [['VICAD-Syn',10,5,5,5,5,5,20,40,945,'frozen per category and view; pair member identities are not shown'],['Eyecandies',6,3,3,3,3,3,12,24,15,'frozen by category; six observations within an object, not independent specimens']])
# Companion sources are checks, not new tests or resamplings.
vv=js('vbsummary.json')
for nm,key in [('CB','C20-B'),('CB40','C20-B40')]:
 p,lo,hi=vv['main'][nm]['ordinary'];r=next(l for l in effects if l[0]==datasets[0] and l[1]==key)
 assert max(abs(x-y) for x,y in zip((p,lo,hi),r[2:5]))<1e-10
for m in ['P','C20','B40']:
 cf=[r for r in tab('vbfixed.csv') if r['method']==m]
 assert len(cf)==10 and sum(int(r['normal_alarmed']) for r in cf)==next(x[-2] for x in risk if x[:2]==[datasets[0],m])
export('vicad-nearby-fpr.csv',['mask','method','target_recall_pct','radius_px','macro_achieved_recall_pct','macro_near_fpr_pct','defined_classes','total_classes'],
 [[r['mask'],r['method'],float(r['target'])*100,r['radius'],100*float(r['macro_actual_recall']),100*float(r['macro_near_fpr']),r['defined_classes'],r['total_classes']] for r in tab('near-fpr-macro.csv') if r['method']=='C20'])
