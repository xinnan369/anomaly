"""Offline reconciliation. Only category-level public tables; no predictions, fitting or bootstrap replay."""
from pathlib import Path
from collections import Counter
from statistics import mean
import csv, json, math
ROOT=Path(__file__).resolve().parents[2]
D=ROOT/'results/task025d'; I=D/'inputs'; X=ROOT/'results/task025c/real'; O=ROOT/'results/task025/a'; T=ROOT/'paper/task025d/tables'
def read(p):
 with p.open(encoding='utf-8-sig',newline='') as stream:return list(csv.DictReader(stream))
def js(p):return json.loads(p.read_bytes())
def write(p,rows):
 assert rows
 with p.open('w',encoding='utf-8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
def one(rows,**kw):
 z=[x for x in rows if all(x[k]==v for k,v in kw.items())]
 if len(z)!=1:raise ValueError((kw,len(z)))
 return z[0]
def near(x,y,tol=1e-8):
 if not math.isclose(float(x),float(y),rel_tol=0,abs_tol=tol):raise ValueError((x,y))
def pc(x):return f'{float(x):.4f}'
def sg(x):return f'{float(x):+.4f}'
def ci(l,h):return f'[{sg(l)}, {sg(h)}]'
def same_budget(point,low,npositive,nneed):
 return point>=.20 and low>0 and npositive>=nneed
def noninferior(low):return low>-.20
def summarize_raw(rows,methods,ap_key,factor):
 sets={m:{r['category'] for r in rows if r['method']==m} for m in methods}
 cset=sets[methods[0]];assert all(x==cset for x in sets.values())
 by={m:{c:float(one(rows,category=c,method=m)[ap_key])*factor for c in sorted(cset)} for m in methods}
 means=[mean(v.values()) for v in by.values()]
 positive=[sum(by[methods[1]][k]>by[m][k] for k in cset) for m in (methods[0],methods[2])]
 return means,positive
def main():
 T.mkdir(parents=True,exist_ok=True)
 vb=read(I/'points/vitb19-points.csv');vs=read(I/'points/vits23a-points.csv');eye=read(I/'points/eye-class-ap.csv')
 effects=read(I/'r2data/ap-effects.csv'); mac=read(I/'r2data/method-ap.csv'); real=read(X/'budget.csv'); primary=read(X/'primary.csv')
 settings=[('VICAD-B-H','ViT-B/H',10,699,vb,['B','C20','B40'],'AP',100),
 ('VICAD-S-H','ViT-S/H',10,699,[r for r in vs if r['mask']=='H'],['B','C20','B40'],'AP',100),
 ('VICAD-S-N','ViT-S/N',10,699,[r for r in vs if r['mask']=='N'],['B','C20','B40'],'AP',100),
 ('Eyecandies','Eyecandies',10,500,eye,['B12','C12','B24'],'ap_fraction',100),
 ('CSEM-MISD','CSEM-MISD',2,76,[r for r in real if r['lights']=='6' and r['rotation']=='0'],['B','C','Full'],'pixel_AP_percent',1)]
 cr=[];t=[r'\begin{tabular}{@{}llrrr@{}}\toprule',r'Protocol / comparison & Classes / items & B (\%) & C (\%) & Full (\%)\\\midrule']; inter=[r'\begin{tabular}{@{}llrlll@{}}\toprule',r'Block & Contrast & $\Delta$ (pp) & Ordinary 95\% & Adjusted & Pass?\\\midrule']
 for id,name,n,m,raw,methods,key,factor in settings:
  assert len({x['category'] for x in raw})==n
  (b,c,f),pos=summarize_raw(raw,methods,key,factor)
  labels=['same budget','full']
  realblock=id=='CSEM-MISD'
  if not realblock:
   for method,value in zip(('B','C20','B40'),(b,c,f)):near(value,one(mac,cohort=id,canonical=method)['pixel_ap_pct'])
  t.append(f'{name} & {n} / {m} & {pc(b)} & {pc(c)} & {pc(f)}'+r'\\')
  for j,(target,d) in enumerate((('C-B',c-b),('C-Full',c-f))):
   if realblock:
    r=one(primary,comparison=target);rec=float(r['delta_macro_pp']);l,h,al,ah=[float(r[k]) for k in ('ci95_low_pp','ci95_high_pp','ci97_5_low_pp','ci97_5_high_pp')];level=97.5
   else:
    r=one(effects,cohort=id,canonical_contrast=('C20-B','C20-B40')[j]);rec=float(r['delta_pp']);l,h,al,ah=[float(r[k]) for k in ('lo95','hi95','adjusted_lo','adjusted_hi')];level=float(r['adjusted_nominal_pct'])
   near(d,rec);assert int(r['positive_classes'])==pos[j] and al<=l<=h<=ah
   ok=same_budget(d,al,pos[j],2 if realblock else 7) if j==0 else noninferior(al)
   if realblock:assert (r['status']!='NOT_ESTABLISHED')==ok
   cr.append(dict(block=id,contrast=target,classes=n,items=m,ap_b_pct=b,ap_c_pct=c,ap_full_pct=f,delta_pp=d,positive_categories=pos[j],ci95_lo_pp=l,ci95_hi_pp=h,adjusted_level_pct=level,adjusted_lo_pp=al,adjusted_hi_pp=ah,decision='YES' if ok else 'NO',interval_source='original paired receipt; no new draws'))
   namecell=name if j==0 else ''
   inter.append(f"{namecell} & "+(r'$C-B$' if j==0 else r'$C-F$')+f" & {sg(d)} & {ci(l,h)} & {ci(al,ah)} & "+('Yes' if ok else 'No')+r'\\')
  if id in ('VICAD-S-N','Eyecandies'):
   t.append(r'\midrule');inter.append(r'\midrule')
 t.append(r'\bottomrule\end{tabular}');inter.append(r'\bottomrule\end{tabular}')
 (T/'main-results.tex').write_text('\n'.join(t+[r'\par\smallskip']+inter)+'\n',encoding='utf-8',newline='\n')
 write(D/'main-results.csv',cr)
 group=sorted({(int(x['lights']),int(x['rotation'])) for x in real});assert group==[(4,0),(4,1),(4,2),(6,0),(6,1),(8,0),(8,1),(8,2),(12,0)] and len(real)==108
 dirs=[];gsrc=read(X/'class_effects.csv');dref=read(X/'direction_sensitivity.csv')
 for l,g in group:
  sub=[x for x in real if x['lights']==str(l) and x['rotation']==str(g)];assert {x['category'] for x in sub}=={'gear','screw'} and {int(x['objects']) for x in sub}=={38}
  vals={m:mean(float(one(sub,category=c,method=m)['pixel_AP_percent']) for c in ('gear','screw')) for m in ('A','B','C','Full','R','P')}
  row=dict(lights=l,rotation=g,formal_primary=int((l,g)==(6,0)),B_pct=vals['B'],C_pct=vals['C'],Full_pct=vals['Full'],R_pct=vals['R'],P_pct=vals['P'],A_pct=vals['A'])
  for m in ('B','Full','R'):
   k=f'C_minus_{m}_AP_pp';row[k]=vals['C']-vals[m];near(row[k],mean(float(one(gsrc,category=z,lights=str(l),rotation=str(g))[k]) for z in ('gear','screw')))
  dirs.append(row)
 for l in (4,6,8,12):
  v=[r['C_pct'] for r in dirs if r['lights']==l];src=one(dref,lights=str(l),method='C');near(min(v),src['min_AP_percent']);near(max(v),src['max_AP_percent'])
 write(D/'directions.csv',dirs)
 ar=js(X/'aggregate.json'); q=[r for r in ar['rows'] if r['lamps']==6 and r['group']==0]
 vals={m:mean(one(q,category=c,method=m)['mse_to_full']['all'] for c in ('gear','screw')) for m in ('C','R','B')}
 mse={'pixel_C_over_'+m:vals['C']/vals[m] for m in ('B','R')}
 diag=ar['normal_fit_and_node_diagnostics']
 raw_node={m:mean(diag[c]['6-0']['node_'+m] for c in diag) for m in ('B','C','R')}
 for m in ('R','B'):
  mse['node_C_over_'+m]=raw_node['C']/raw_node[m]
  for kind in ('pixel','node'):near(mse[kind+'_C_over_'+m],ar['equal_class_error_ratios']['6-0'][kind+'_C_to_'+m],1e-12)
 mse.update({c+'_normal_Q_ratio':diag[c]['6-0']['Q_C']/diag[c]['6-0']['Q_R'] for c in diag})
 for c in diag:near(mse[c+'_normal_Q_ratio'],diag[c]['6-0']['Q_ratio'])
 alarmrows=[];old=read(O/'operating_points.csv');ex=read(X/'object_alarm.csv');base=read(O/'baseline.csv');ind=read(O/'paired_ci.csv')
 for rule in ['D0','D3']:
  z=[x for x in old if x['method']=='C20' and x['mode']=='R95' and x['rule']==rule];assert len(z)==10 and len({x['category'] for x in z})==10
  obj=dict(block='M2AD',class_scope='all ten',rule=rule)
  for k in ('fp','tn','tp','fn'):obj[k]=sum(int(r[k]) for r in z)
  obj['fpr_pct']=mean(100*int(r['fp'])/int(r['normal']) for r in z);near(obj['fpr_pct'],100*obj['fp']/(obj['fp']+obj['tn']));alarmrows.append(obj)
  for cat in ('gear','screw'):
   rr=one(ex,category=cat,lights='6',rotation='0',method='C',readout=rule);v={k:int(rr[k.upper()]) for k in ('fp','tn','tp','fn')}
   assert v['fp']+v['tn']==v['tp']+v['fn']==19; near(v['fp']/19,rr['FPR_at_R95'])
   alarmrows.append(dict(block='CSEM',class_scope=cat,rule=rule,**v,fpr_pct=100*v['fp']/19))
 write(D/'object-counts.csv',alarmrows)
 onea=lambda rule:one(alarmrows,block='M2AD',rule=rule)['fpr_pct']
 pair=one(ind,method='C20',mask='-',metric='fpr');near(onea('D3')-onea('D0'),100*float(pair['point'])); mbase=[x for x in base if x['method']=='C20']
 oldbase={k:sum(int(x[k]) for x in mbase) for k in ('normal_objects','normal_alerts','normal_pixels','alarm_pixels')}
 oldbase['pixel_fpr_pct']=100*oldbase['alarm_pixels']/oldbase['normal_pixels']
 rawcost=read(I/'r2cost/by-class.csv');cost=read(I/'r2cost/overall.csv')
 def cs(m):
  measured=float(one(cost,method=m)['mean_s']);v=[float(r['mean_s']) for r in rawcost if r['method']==m];assert len(v)==10;near(mean(v),measured);return measured
 c,b,f=[cs(m) for m in ('C20','B','B40')];p95={m:float(one(cost,method=m)['p95_s']) for m in ('C20','B','B40')}
 eff=dict(C20_mean_s=c,B20_mean_s=b,B40_mean_s=f,mean_saving_pct=100*(1-c/f),same_budget_difference_s=b-c,p95_s=p95,p95_saving_pct=100*(1-p95['C20']/p95['B40']))
 br=read(I/'points/baseline-coverage.csv');mmap={'Retained P (ViT-B)':'ViT-B/P','C20 (ViT-B)':'ViT-B/C20','INP-Former (strict)':'INP-Former','Dinomaly (strict)':'Dinomaly original','Dinomaly (stabilized)':'Dinomaly stabilized','PatchCore':'PatchCore','AnomalyDINO':'AnomalyDINO'}
 tab=[r'\begin{tabular}{lrrr}\toprule',r'Method & All 10 & Common 9 & Doll only\\\midrule']
 for name,k in mmap.items():
  v=[one(br,panel=p,method=k)['Pixel_AP_pct'] for p in ('ALL10','COMMON9_EX_DOLL','DOLL_ONLY_DIAGNOSTIC')];tab.append(' & '.join([name]+['--' if s=='NA' else f'{float(s):.2f}' for s in v])+r'\\')
 (T/'baseline-comparison.tex').write_text('\n'.join(tab+[r'\bottomrule\end{tabular}'])+'\n',encoding='utf-8',newline='\n')
 aux={'pixel_and_node_ratio_method':'ratio of equal-category mean errors against Full, not mean of within-category ratios','mechanism':mse,'frozen_normal_alarm':oldbase,'D3_minus_D0_M2AD_ordinary95_pp':[100*float(pair[k]) for k in ['lower95','upper95']],'M2AD_timing_V3':eff,'real_resource_receipt':ar['resource_accounting'],'historical_ci_replay_this_revision':False,'real_ci_replay_this_revision':False,'new_test_scoring':False,'conformance':'PASS'}
 (D/'recalculation.json').write_text(json.dumps(aux,indent=2,sort_keys=True)+'\n',encoding='utf-8',newline='\n')
 return cr,dirs,aux
if __name__=='__main__':
 rows,groups,aux=main();print(f'{len(rows)} contrasts; {len(groups)} paired lighting groups; {aux["conformance"]}')
