"""Render already-scored TASK-025C aggregates into the pre-registered result table headers. No raw images, IDs or weights accepted.
Invocation: python render_aggregate_tables.py --aggregate ... --headers ... --output ... [--simulation]
"""
import argparse,csv,json,math,pathlib,re
def main():
 a=argparse.ArgumentParser(); a.add_argument('--aggregate',type=pathlib.Path,required=True); a.add_argument('--headers',type=pathlib.Path,required=True); a.add_argument('--output',type=pathlib.Path,required=True); a.add_argument('--simulation',action='store_true'); v=a.parse_args()
 d=json.loads(v.aggregate.read_text('utf8'))
 def require(x,m):
  if not x: raise ValueError(m)
 require(d['status']==('SYNTHETIC_ONLY' if v.simulation else 'EXPLORATORY_EXTERNAL') and d['study_scope']==('SYNTHETIC_ONLY' if v.simulation else 'EXPLORATORY_ONLY'),'publication scope mismatch')
 require(d['independent_primary']['status']=='PASS' and d['independent_primary']['checks']==4 and d['primary']['draws']==10000 and d['primary']['seed']==420253,'missing independent checks')
 require(not v.output.exists(),'use a new empty output directory')
 require(set(d['population'])=={'gear','screw'},'category mismatch')
 for p in d['population'].values(): require((p['normal'],p['abnormal'])==((2,2) if v.simulation else (19,19)),'invalid blind cohort')
 pref='SYNTHETIC_ONLY__' if v.simulation else ''
 vol=d['primary']['contrasts'];pr=[]
 for k in ['C-B','C-Full']:
  s=vol[k];pr.append([k,s['point_pp'],*s['ordinary95'],*s['adjusted97_5'],s['undefined'],s['positive_classes'],2,pref+s['verdict']])
 phase={'A':'O','B':'O plus balanced H/V/D','R':'balanced OD/HV random','C':'balanced OD/HV normal-fitted','Full':'O/H/V/D','P':'reuse A scores and B ranks'};budget=[];obj=[];mech=[]
 groups={(L,i) for L,n in ((4,3),(6,2),(8,3),(12,1)) for i in range(n)}
 expected={(c,L,g,m) for c in ('gear','screw') for L,g in groups for m in phase}
 rows=d['rows'];require(len(rows)==108 and {(r['category'],r['lamps'],r['group'],r['method']) for r in rows}==expected,'missing a group/method/class')
 for r in rows:
  c,L,g,m=(r[x] for x in ('category','lamps','group','method'));subset=[c,L,g,m]
  require(r['budget']=={'A':L,'B':2*L,'C':2*L,'R':2*L,'Full':4*L,'P':None}[m],'logical compute change')
  budget.append(subset+[r['budget'],r['ap']*100,d['population'][c]['n'],phase[m],('rank transfer; no additional encodes' if m=='P' else 'frozen 224x224 pixel score') if not v.simulation else 'SYNTHETIC_ONLY 23x23 evaluation grid',d['status']])
  for read in ('D0','D1','D2','D3'):
   x=r['object'][read];s=x['points'];t=s['R95'];require(t['tp']+t['fn']==d['population'][c]['abnormal'] and t['fp']+t['tn']==d['population'][c]['normal'],'confusion denominator')
   obj.append(subset+[read,x['AUROC'],x['AP'],t['fpr'],s['F05']['recall'],s['F01']['recall'],t['fp'],t['tn'],t['tp'],t['fn']])
 for e in d['effects']:
  c,L,g=(e[x] for x in ('category','lamps','group'));q=d['normal_fit_and_node_diagnostics'][c][f'{L}-{g}']
  mech.append([c,L,g,e['C_minus_R_pp'],q['Q_ratio'],q['node_C_to_R'],q['node_C_to_B'],q['pixel_C_to_R'],q['pixel_C_to_B']])
 require([len(x) for x in [pr,budget,obj,mech]]==[2,108,432,18],'table cardinality')
 v.output.mkdir(parents=True)
 for fn,items in zip(['primary.csv','budget.csv','object_alarm.csv','mechanism.csv'],[pr,budget,obj,mech]):
  with (v.headers/fn).open(encoding='utf-8-sig',newline='') as z: cols=next(csv.reader(z))
  with (v.output/(pref+fn)).open('x',encoding='utf-8',newline='') as z:
   w=csv.writer(z,lineterminator='\n');w.writerow(cols)
   for row in items:
    require(len(row)==len(cols),'schema changed: '+fn)
    require(all(not isinstance(x,float) or math.isfinite(x) for x in row),'nonfinite table cell')
    w.writerow(['NA' if x is None else x for x in row])
 (v.output/'README.md').write_text(('**SYNTHETIC_ONLY; not a study result.**\n\n' if v.simulation else '')+'Tables are projections of the independently checked aggregate. `primary.csv` differences/intervals and the C−R mechanism difference are in percentage points; `budget.csv` Pixel AP is in percent. Object AUROC, AP, FPR, and recall are proportions. FP/TN/TP/FN in `object_alarm.csv` are at the within-method diagnostic R95 operating point, not a deployment threshold. F05/F01 are diagnostic extrema and do not establish 5% or 1% deployment validity. Complete confusion counts at every diagnostic point and undefined/tie status remain in the validated aggregate. P reuses A and B; its additional logical encoding budget is not tabulated as a separately run model. Node/pixel error ratios have Full as their reference; undefined denominators are NA.\n',encoding='utf8')
 if not v.simulation:
  def extra(name,columns,items):
   with (v.output/name).open('x',encoding='utf8',newline='') as z:
    ww=csv.writer(z,lineterminator='\n');ww.writerow(columns)
    for r in items:ww.writerow(['NA' if a is None else a for a in r])
  extra('localization_risk.csv',['category','lights','rotation','method','AUPRO30','AUPRO05','AUPRO_variant','normal_background_FPR','anomalous_background_FPR','region_hits','regions','tiny_hits','tiny_regions','foreground_pixels','foreground_TP'],([r['category'],r['lamps'],r['group'],r['method'],r['AUPRO30'],r['AUPRO05'],r['aupro_status'],*[r['risk'][k] for k in ('normal_background_fpr','abnormal_background_fpr','region_hits','regions','tiny_hits','tiny_regions','foreground_pixels','foreground_tp')]] for r in rows))
  extra('direction_sensitivity.csv',['lights','method','number_fixed_groups','first_AP_percent','min_AP_percent','max_AP_percent','scope'],([r['lamps'],r['method'],r['groups'],*[r[k]*100 if r[k] is not None else None for k in ('first_AP','min_AP','max_AP')],'descriptive only'] for r in d['direction_ranges']))
  extra('class_effects.csv',['category','lights','rotation','C_minus_B_AP_pp','C_minus_Full_AP_pp','C_minus_R_AP_pp'],([r['category'],r['lamps'],r['group'],r['C_minus_B_pp'],r['C_minus_Full_pp'],r['C_minus_R_pp']] for r in d['effects']))
 print(json.dumps(dict(scope=d['study_scope'],table_row_counts=[2,108,432,18],independent_checks=4)))
if __name__=='__main__':main()
