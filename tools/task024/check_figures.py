"""Check portable PDF/SVG output and numeric source data. No external input."""
from pathlib import Path
import argparse, csv, collections, hashlib, json, math, re
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
from pypdf import PdfReader
p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[2]);p.add_argument('--receipt',type=Path);args=p.parse_args()
root=args.root; d=root/'results/task024/D/data'; figs=root/'paper/task024/figures'; tabs=root/'paper/task024/tables'
def reader(n):return pd.read_csv(d/n)
co=['VICAD-B-H','VICAD-S-H','VICAD-S-N','Eyecandies']
methods=reader('method-ap.csv');effect=reader('ap-effects.csv');classes=reader('class-ap-effects.csv')
risk=reader('risk-and-metrics.csv');msk=reader('mask-populations.csv');geom=reader('phase-geometry.csv');budget=reader('matched-allocations.csv')
assert tuple(geom.phase)==('O','H','V','D') and list(zip(geom.dx_px,geom.dy_px))==[(0,0),(7,0),(0,7),(7,7)]
assert list(budget.candidate_encodes*2)==list(budget.full_encodes) and np.all(budget[['phase_O','phase_H','phase_V','phase_D']].sum(axis=1)==budget.candidate_encodes)
for cc in co:
 m=methods[methods.cohort==cc].set_index('canonical');c=classes[classes.cohort==cc]
 for comp,full in [('B','C20-B'),('B40','C20-B40')]:
  paperdiff=float((m.loc['C20','pixel_ap_pct']-m.loc[comp,'pixel_ap_pct']))
  rec=effect[(effect.cohort==cc)&(effect.canonical_contrast==full)].iloc[0];assert math.isclose(paperdiff,rec.delta_pp,abs_tol=1e-10)
  assert rec.adjusted_lo<=rec.lo95<=rec.delta_pp<=rec.hi95<=rec.adjusted_hi
 assert abs(c.candidate_ap_pct.mean()-m.loc['C20','pixel_ap_pct'])<1e-10
 assert len(c)==10 and (c.lo95.notna().sum()==(10 if cc=='Eyecandies' else 0))
 qsame=effect[(effect.cohort==cc)&(effect.canonical_contrast=='C20-B')].iloc[0];assert int((c.delta_vs_samebudget_pp>0).sum())==int(qsame.positive_classes)
 rr=risk[(risk.cohort==cc)&(risk.canonical=='C20')].iloc[0];assert abs(rr.AP_pct-m.loc['C20','pixel_ap_pct'])<1e-9
for baseline in ['B','B40']:
 a=effect[effect.canonical_contrast==('C20-'+baseline)].set_index('cohort').delta_pp
 b=effect[effect.canonical_contrast=='(C20-'+baseline+')N-(C20-'+baseline+')H'].iloc[0]
 assert abs(a['VICAD-S-N']-a['VICAD-S-H']-b.delta_pp)<1e-12 and b.adjusted_lo<0<b.adjusted_hi
m=msk.set_index('mask');assert tuple(m.empty_abnormal)==(68,0) and tuple(m.positive_pixels)==(88383,282328)
assert set(risk[(risk.canonical=='C20')&(risk.cohort.isin(['VICAD-S-H','VICAD-S-N']))].normal_alarmed)=={177}
s=reader('efficiency.csv').set_index('method').seconds_equal_class_mean; assert abs(100*(1-s.C20/s.B40)-42.78392401283257)<1e-8
summary={}
for stem in ['fig01_geometry','fig02_efficiency','fig03_effects','fig04_classes','fig05_masks_risk','fig06_mechanism']:
 svg=figs/(stem+'.svg'); pdf=figs/(stem+'.pdf'); el=ET.parse(svg).getroot(); texts=[e for e in el.iter() if e.tag.endswith('}text')]
 assert len(texts)>15 and not any(e.tag.endswith('}image') for e in el.iter()),stem
 r=PdfReader(pdf);assert len(r.pages)==1 and len(r.pages[0].extract_text())>180
 g=r.pages[0];resources=g['/Resources'].get_object();assert '/Font' in resources
 fonts=[o.get_object() for o in resources['/Font'].get_object().values()];assert all(fo['/Subtype']=='/Type0' for fo in fonts),stem
 have_embedded=[]
 for fo in fonts:
  ds=fo.get('/DescendantFonts',[])
  for df in ds:
   fd=df.get_object()['/FontDescriptor'].get_object();have_embedded.append('/FontFile2' in fd)
 assert have_embedded and all(have_embedded),stem
 summary[stem]={'svg_editable_text_items':len(texts),'pdf_single_page':True,'embedded_truetype':True,'pdf_width_pt':float(g.mediabox.width),'pdf_height_pt':float(g.mediabox.height),'pdf_sha256':hashlib.sha256(pdf.read_bytes()).hexdigest(),'svg_sha256':hashlib.sha256(svg.read_bytes()).hexdigest()}
for name in ['tab_d_ablation','tab_d_risk','tab_d_sensitivity']+[f'tab_d_classes_{i}' for i in range(1,5)]:
 t=(tabs/(name+'.tex')).read_text();assert r'\begin{tabular}' in t and r'\end{tabular}' in t and 'nan' not in t.lower() and len(t)>180
out={'scope':'public pinned source validation, no inference or scoring','status':'PASS','cohorts':4,'class_effects':40,'display_quality_checks':summary,'numeric_checks':['AP from six method rows, both main effects in each cohort against archive','adjusted vs ordinary intervals and positivity count source','candidate macro from ten class AP values and risk table duplicate','paired H/N difference-in-differences from point contrasts only (CI retained from paired source)','H empty=68/N empty=0; H positives=88383/N positives=282328; ViT-S C20 177/200 normal alarms both masks','paired V3 time saving from independently authenticated means','two selected phase slices per light and full-set alignment metadata']}
if args.receipt:args.receipt.write_text(json.dumps(out,indent=2)+'\n',encoding='utf-8',newline='\n')
print('PASS: 6 SVG/PDF pairs, 7 tables, 40 class effects, archived ratios & masks.')
