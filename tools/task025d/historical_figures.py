"""Regenerate all TASK-024D vector figures and LaTeX tabular fragments offline.
Run from any directory: python tools/task025d/historical_figures.py [--root ROOT].
"""
from pathlib import Path
import argparse, csv, os, json, datetime as dt
os.environ.setdefault('SOURCE_DATE_EPOCH','1767225600')
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle, FancyBboxPatch, FancyArrowPatch
import numpy as np
import pandas as pd

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[2])
args=parser.parse_args();repo=args.root;dd=repo/'results/task025d/inputs/r2data';fd=repo/'paper/task025d/figures';td=repo/'paper/task025d/tables'
fd.mkdir(parents=True,exist_ok=True);td.mkdir(parents=True,exist_ok=True)
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.labelsize':8,'xtick.labelsize':7.6,'ytick.labelsize':7.7,
 'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#78909A','axes.labelcolor':'#243741','xtick.color':'#344B54','ytick.color':'#344B54',
 'axes.linewidth':.6,'xtick.major.size':3,'ytick.major.size':0,'svg.fonttype':'none','pdf.fonttype':42,'ps.fonttype':42,'svg.hashsalt':'xinnan369-task024D-published-1',
 'savefig.facecolor':'white','axes.facecolor':'white','text.color':'#223943','lines.solid_capstyle':'round'})
ink='#1F3540';mute='#506571';teal='#00756D';blue='#2E60A1';orange='#B75A20';gray='#93A0A6';light='#E5EAEB';violet='#764C90'
df=lambda f:pd.read_csv(dd/f,keep_default_na=True)
ab=df('method-ap.csv');eff=df('efficiency.csv');ef=df('ap-effects.csv');cat=df('class-ap-effects.csv');risk=df('risk-and-metrics.csv');pop=df('mask-populations.csv');mech=df('mechanism.csv')
co=['VICAD-B-H','VICAD-S-H','VICAD-S-N','Eyecandies']; names=['ViT-B / H','ViT-S / H','ViT-S / N','Eyecandies']; pal=[gray,blue,orange,teal]
def head(f,title,sub):
 f.text(.055,.965,title,fontsize=13.5,fontweight='bold',va='top',color=ink)
 f.text(.055,.903,sub,fontsize=8.25,va='top',color=mute,linespacing=1.35)
def lab(ax,t):
 ax.set_title(t,loc='left',fontsize=9.3,color=ink,fontweight='bold',pad=8)
def clean(ax):
 ax.grid(axis='x',color=light,lw=.7,zorder=0);ax.spines['left'].set_visible(False);ax.set_axisbelow(True);ax.tick_params(axis='y',pad=4)
def save(f,n):
 f.canvas.draw(); w,h=f.get_size_inches(); bb=f.get_tightbbox(f.canvas.get_renderer())
 if not (bb.x0>-.025 and bb.y0>-.025 and bb.x1<w+.025 and bb.y1<h+.025):raise ValueError((n,'ink outside canvas',str(bb),(w,h)))
 f.savefig(fd/(n+'.svg'),metadata={'Date':'2026-12-25','Creator':'TASK-024 public-table plotter'})
 f.savefig(fd/(n+'.pdf'),metadata={'Creator':'TASK-024 public-table plotter','CreationDate':dt.datetime(2026,12,25,tzinfo=dt.timezone.utc),'ModDate':dt.datetime(2026,12,25,tzinfo=dt.timezone.utc)})
 plt.close(f)
def pt(a,x,y,txt,sz=8,**kw):return a.text(x,y,txt,transform=a.transAxes,fontsize=sz,**kw)
def box(ax,x,y,w,h,l,fc,ec):
 r=FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.008,rounding_size=0.012',facecolor=fc,edgecolor=ec,lw=.75,
    transform=ax.transAxes,clip_on=False);ax.add_patch(r);pt(ax,x+w/2,y+h/2,l,7.3,va='center',ha='center',color=ink)
def arrow(ax,x1,x2,y):
 ax.add_patch(FancyArrowPatch((x1,y),(x2,y),arrowstyle='-|>',mutation_scale=9,lw=.8,color=mute,transform=ax.transAxes))
def fig1():
 f=plt.figure(figsize=(7.35,5.45));head(f,'Four offset grids, one frozen allocation','Schematic only. Coordinates are input pixels; no image, score map or defect mask is illustrated.')
 a=f.add_axes([.077,.486,.29,.302]);a.set_aspect('equal',adjustable='box')
 geom=df('phase-geometry.csv')
 for loc,row in geom.iterrows():
  dx,dy=int(row.dx_px),int(row.dy_px);pts=[(x,y) for y in range(dy,23,14) for x in range(dx,23,14)]
  a.scatter(*zip(*pts),s=42,marker=['o','s','^','D'][loc],edgecolors='white',linewidths=.5,color=[blue,orange,teal,violet][loc],zorder=3)
 a.set(xlim=(-3,24),ylim=(24,-3),xticks=[0,7,14,21],yticks=[0,7,14,21],xlabel='x (px)',ylabel='y (px)')
 a.grid(color=light,lw=.6);lab(a,'a   Patch-grid offsets')
 a=f.add_axes([.41,.49,.545,.31]);a.set_axis_off();pt(a,0,1,'b   Per-phase geometry',9.3,fontweight='bold')
 for x,label in [(0,'Phase'),(.22,'(dx, dy), px'),(.56,'Valid H × W')]:pt(a,x,.80,label,7.9,fontweight='bold',color=mute)
 for i,row in geom.iterrows():
  y=.60-i*.17;pt(a,0,y,row.phase,8.2,color=[blue,orange,teal,violet][i],fontweight='bold');pt(a,.22,y,f'({int(row.dx_px)}, {int(row.dy_px)})');pt(a,.56,y,f'{int(row.valid_h)} × {int(row.valid_w)}')
 a=f.add_axes([.055,.02,.90,.394]);a.set_axis_off();pt(a,0,.95,'c   Pair and allocate on normal references',9.3,fontweight='bold')
 pt(a,0,.80,'Fit once: select a minimum-cost perfect matching; freeze which member takes each phase pair.',7.9)
 for i,row in df('matched-allocations.csv').iterrows():
  n,pair,col=int(row.n_lights),int(row.n_pairs),[blue,teal][i]
  y=.59-i*.15;pt(a,0,y,f'{n} lights',8.1,fontweight='bold',color=col)
  pt(a,.135,y,f'{pair} pairs');pt(a,.253,y,'one takes O+D  |  mate takes H+V')
  pt(a,.68,y,f'{pair} of each phase   →   {2*n} / {4*n} enc.')
 pt(a,0,.29,'d   Query: selected slices only',9.3,fontweight='bold')
 for x,w,l in [(0,.25,'Frozen encoder + normal NN'),(.285,.19,'Align to 63 × 63'),(.51,.18,'Average slices'),(.725,.25,'Read out at 224 × 224')]:box(a,x,.07,w,.13,l,'#F2F6F5','#A5BDBB')
 for s,e in [(.25,.284),(.475,.509),(.69,.724)]:arrow(a,s,e,.135)
 save(f,'fig01_geometry')
def fig2():
 f=plt.figure(figsize=(7.35,4.25));head(f,'Where the encodings save time','Left: historical ViT-B / H seen-cohort AP (699 objects). Right: V3 timing on 59 normal-development objects.')
 yy=np.arange(len(eff))[::-1]; labs=[f'{r.method}  ·  {r.encodings_per_view}' for r in eff.itertuples()]
 a=f.add_axes([.15,.25,.33,.48]);clean(a);a.set(xlim=(13.25,16.52),ylim=(-.6,4.65),yticks=yy,yticklabels=labs,xticks=[13.5,14.5,15.5,16.5],xlabel='Macro Pixel AP (%)');lab(a,'a   Method · encodings/view')
 b=f.add_axes([.59,.25,.345,.48]);clean(b);b.set(xlim=(0,65),ylim=(-.6,4.65),yticks=yy,yticklabels=[],xticks=[0,15,30,45,60],xlabel='Seconds / complete 12-view object');lab(b,'b   Actual latency')
 for y,r in zip(yy,eff.itertuples()):
  c=teal if r.method=='C20' else blue if r.method=='B40' else gray
  a.scatter(r.historical_vb_h_ap_pct,y,s=38,color=c,zorder=3);a.annotate(f'{r.historical_vb_h_ap_pct:.2f}',(r.historical_vb_h_ap_pct,y),xytext=(5,0),textcoords='offset points',va='center',fontsize=7.4)
  b.barh(y,r.seconds_equal_class_mean,color=c,height=.34,zorder=2)
  b.text(r.seconds_equal_class_mean+.8,y,f'{r.seconds_equal_class_mean:.2f}',va='center',fontsize=7.3)
 f.text(.055,.097,'C20 vs B40: 42.78% less elapsed time (paired 95% CI 42.29–43.30%); 1.75× as fast.',fontsize=8.1,color=ink,fontweight='bold')
 f.text(.055,.045,'Five repeats → one median per object → equal-class mean. R20 was not timed. Encodings are counts, not seconds.',fontsize=7.5,color=mute)
 save(f,'fig02_efficiency')
def fig3():
 f=plt.figure(figsize=(7.35,4.56));head(f,'Paired AP effects at fixed and full budgets','Rows are evidence blocks, not independent replications. ViT-S / H and N score exactly the same saved predictions.')
 yy=np.arange(4)[::-1]
 for z,(key,xaxis,xlim,xtick) in enumerate([('C20-B','a   C − same-budget B',(-.03,.67),[0,.2,.4,.6]),('C20-B40','b   C − full sampling',(-.23,.13),[-.2,-.1,0,.1])]):
  a=f.add_axes([.20+.405*z,.335,.325,.39]);clean(a);lab(a,xaxis)
  a.set(xlim=xlim,ylim=(-.55,3.55),yticks=yy,yticklabels=names if z==0 else [],xticks=xtick,xlabel='Δ macro Pixel AP (pp)')
  a.axvline(0,color=ink,lw=.75);
  if z:a.axvline(-.20,color=orange,ls=(0,(3,2)),lw=1)
  else:a.axvline(.20,color=orange,ls=(0,(3,2)),lw=1)
  for i,(cc,y) in enumerate(zip(co,yy)):
   q=ef[(ef.cohort==cc)&(ef.canonical_contrast==key)].iloc[0]
   a.plot([q.adjusted_lo,q.adjusted_hi],[y,y],lw=1,color=pal[i],solid_capstyle='butt');a.plot([q.lo95,q.hi95],[y,y],lw=3,color=pal[i],solid_capstyle='butt')
   a.scatter(q.delta_pp,y,c=pal[i],edgecolors='white',s=34,linewidths=.64,zorder=3)
 f.text(.055,.169,'Thick: paired 95% CI. Thin: family-adjusted CI (99.17% for historical ViT-B; 97.5% otherwise).',fontsize=7.7)
 f.text(.055,.109,'Dashed lines: +0.20 pp point-gain target (left); −0.20 pp noninferiority bound (right).',fontsize=7.7)
 f.text(.055,.052,'N: C20 is below B40; its adjusted interval is negative but stays above the prespecified loss bound.',fontsize=7.7,color=mute)
 save(f,'fig03_effects')

def fig4():
 f=plt.figure(figsize=(7.35,5.55));head(f,'Class effects behind the macro average','C minus the two-encodings-per-light baseline. VICAD-Syn: class points. Eyecandies: within-class 95% CIs.')
 a=f.add_axes([.13,.25,.315,.51]);b=f.add_axes([.672,.25,.29,.51]);clean(a);clean(b)
 cats=sorted(cat[cat.cohort==co[0]].category);ecats=sorted(cat[cat.cohort==co[3]].category); yy=np.arange(10)[::-1]
 a.set(xlim=(-.3,1.55),ylim=(-.55,9.55),yticks=yy,yticklabels=cats,xlabel='C20 − B (pp)',xticks=[0,.5,1,1.5]);lab(a,'a   VICAD-Syn')
 b.set(xlim=(-1.85,2.25),ylim=(-.55,9.55),yticks=yy,yticklabels=[x.replace('Chocolate','Choc. ').replace('CandyCane','Candy Cane').replace('GummyBear','Gummy Bear').replace('HazelnutTruffle','Hazelnut Truffle').replace('LicoriceSandwich','Licorice Sandwich').replace('PeppermintCandy','Peppermint Candy') for x in ecats],xlabel='C12 − B12 (pp)',xticks=[-1,0,1,2]);lab(b,'b   Eyecandies')
 for ax in (a,b):ax.axvline(0,c=ink,lw=.75)
 for i,cc in enumerate(co[:3]):
  q=cat[cat.cohort==cc].set_index('category').loc[cats]
  a.scatter(q.delta_vs_samebudget_pp,yy+[.21,0,-.21][i],color=pal[i],marker=['o','s','^'][i],s=20,zorder=3)
 q=cat[cat.cohort==co[3]].set_index('category').loc[ecats]
 for y,r in zip(yy,q.itertuples()):
  b.plot([r.lo95,r.hi95],[y,y],lw=1.2,color=teal);b.scatter(r.delta_vs_samebudget_pp,y,color=teal,s=18,zorder=3)
 handles=[Line2D([0],[0],ls='None',marker=m,color=c,label=n,ms=4.8) for m,c,n in zip(['o','s','^'],pal,names)]
 f.legend(handles=handles,loc='lower left',bbox_to_anchor=(.062,.115),ncols=3,frameon=False,fontsize=7.3,handlelength=.8,columnspacing=1.5)
 f.text(.055,.085,'Holder loses to B under both ViT-S masks. Eyecandies C12 absolute AP is only 3.25% for Lollipop and 4.28% for Candy Cane.',fontsize=7.35)
 f.text(.055,.035,'The Eyecandies macro gain does not imply a gain in every class; these 10 class intervals are not simultaneous.',fontsize=7.35,color=mute)
 save(f,'fig04_classes')
def fig5():
 f=plt.figure(figsize=(7.35,5.47));head(f,'Change the mask, not the prediction','Same 699 VICAD-Syn objects and frozen ViT-S maps. H: bilinear, keep 255. N: nearest, keep nonzero.')
 sH=risk[(risk.cohort==co[1])&(risk.canonical=='C20')].iloc[0]
 sN=risk[(risk.cohort==co[2])&(risk.canonical=='C20')].iloc[0]
 a=f.add_axes([.21,.48,.32,.30]);clean(a);lab(a,'a   C20 metric profile')
 labels=['Pixel AP','AUPRO@.30','AUPRO@.05','Tiny PRO','Fixed recall'];ks=['AP_pct','AUPRO30_pct','AUPRO05_pct','tiny_PRO_pct','fixed_recall_pct'];ys=np.arange(5)[::-1]
 a.set(xlim=(0,102),ylim=(-.5,4.5),yticks=ys,yticklabels=labels,xticks=[0,25,50,75,100],xlabel='Equal-class mean (%)')
 for k,y in zip(ks,ys):
  a.plot([sH[k],sN[k]],[y,y],color=gray,lw=1.1);a.scatter(sH[k],y,s=30,color=blue,zorder=3);a.scatter(sN[k],y,s=30,marker='^',color=orange,zorder=4)
 a=f.add_axes([.66,.49,.282,.28]);clean(a);lab(a,'b   Paired N − H interaction')
 lev=['C − B','C − full'];a.set(xlim=(-.065,.13),ylim=(-.45,1.5),yticks=[1,0],yticklabels=lev,xticks=[-.05,0,.05,.10],xlabel='Difference in AP effects (pp)');a.axvline(0,c=ink,lw=.7)
 did=ef[ef.cohort=='DID N-H'];assert len(did)==2
 for y,(_,r) in zip([1,0],did.iterrows()):
  a.plot([r.adjusted_lo,r.adjusted_hi],[y,y],color=teal,lw=1);a.plot([r.lo95,r.hi95],[y,y],color=teal,lw=3.2);a.scatter(r.delta_pp,y,color=teal,edgecolor='white',linewidth=.5,s=30,zorder=3)
 f.text(.055,.37,'H: circle     N: triangle',fontsize=8,color=ink);f.text(.32,.37,'Right: thick 95%, thin 97.5% family-adjusted intervals; both include zero.',fontsize=7.2,color=mute)
 a=f.add_axes([.055,.066,.90,.25]);a.set_axis_off()
 pt(a,0,.93,'c   Distinct denominators at the frozen threshold',9.3,fontweight='bold')
 for x,(big,title,note) in zip([0,.335,.67],[
   (f'{int(pop.iloc[0].empty_abnormal)} → {int(pop.iloc[1].empty_abnormal)}','abnormal objects / 499','with an empty evaluation mask'),
   (f'{sH.normal_bg_fpr_pct:.3f}%','normal-background pixels','flagged (equal-class rate; H = N)'),
   (f'{int(sH.normal_alarmed)} / {int(sH.normal_n)}','normal objects','with ≥1 pixel above threshold')]):
  pt(a,x,.52,big,16,fontweight='bold',color=teal if x>.5 else blue)
  pt(a,x,.31,title,8,fontweight='bold');pt(a,x,.13,note,7.1,color=mute)
 save(f,'fig05_masks_risk')
def fig6():
 f=plt.figure(figsize=(7.35,4.45));head(f,'A better normal-fit design is not an AP guarantee','Normal-fit expectation, pixel error to full sampling, and localization AP are different endpoints.')
 specs=[('expected_Q_C_over_R','a   Normal-fit Q','Expected error ratio',(.70,1.085),[.75,.9,1]),('pixel_MSE_C_over_R','b   Realized MSE','Pixel MSE ratio',(.70,1.085),[.75,.9,1]),('AP_C_minus_R','c   Detection ranking','Δ Pixel AP (pp)',(-.075,.27),[0,.1,.2])]
 for i,(key,title,xlab,xlim,xt) in enumerate(specs):
  a=f.add_axes([[.165,.448,.727][i],.32,.21,.385]);clean(a);lab(a,title);a.set(xlim=xlim,ylim=(-.55,1.55),yticks=[1,0],yticklabels=['ViT-B / H','Eyecandies'] if i==0 else [],xticks=xt,xlabel=xlab)
  a.axvline(1 if i<2 else 0,lw=.8,color=ink,ls=(0,(3,2)))
  for co0,y,c in [(co[0],1,blue),(co[3],0,teal)]:
   r=mech[(mech.cohort==co0)&(mech.measure==key)].iloc[0]
   if not np.isnan(r.lo95):a.plot([r.lo95,r.hi95],[y,y],lw=1.35,color=c,zorder=2)
   a.scatter(r.point,y,s=36,color=c,zorder=3);a.annotate(f'{r.point:+.3f}' if i==2 else f'{r.point:.3f}',(r.point,y),xytext=(0,8),textcoords='offset points',ha='center',color=ink,fontsize=7.25)
 f.text(.055,.18,'Q: error averaged over possible signs on 180 fit normals per dataset; no interval reported for the fit point.',fontsize=7.65)
 f.text(.055,.12,'MSE: realized pixel error to full sampling on the evaluation cohort. AP: class-macro rank metric, not an MSE.',fontsize=7.65)
 f.text(.055,.06,'Whiskers: paired 95% CIs. Dashed: no difference (ratio 1 or difference 0). Lower ratios and higher AP favor C.',fontsize=7.4,color=mute)
 save(f,'fig06_mechanism')

def subst(v):return str(v).replace('&',r'\&').replace('%',r'\%').replace('_',r'\_')
def tabular(name,align,headers,rows):
 txt=['% Generated from results/task025d/inputs/r2data; not a floating environment.',r'\begin{tabular}{'+align+'}',r'\toprule',' & '.join(headers)+r' \\',r'\midrule']
 for r in rows:txt.append(' & '.join(str(z) for z in r)+r' \\')
 txt.extend([r'\bottomrule',r'\end{tabular}']);(td/name).write_text('\n'.join(txt)+'\n',encoding='utf-8',newline='\n')
def tables():
 mm=['A','B','P','R20','C20','B40'];short=['A','B','P','R','C','Full'];rr=[]
 for name,m in zip(short,mm):
  arr=[ab[(ab.cohort==c)&(ab.canonical==m)].iloc[0] for c in co]
  rr.append([name,f'{arr[0].encodings_per_view}/{arr[-1].encodings_per_view}']+[f'{r.pixel_ap_pct:.4f}' for r in arr])
 tabular('tab_d_ablation.tex','lrrrrr',['Method',r'Enc.\ (10/6)','B/H','S/H','S/N','Eye.'],rr)
 rr=[]
 for mask in ('H','N'):
  r=pop[pop['mask']==mask].iloc[0];rr.append([mask,f'{int(r.abnormal)} / {int(r.normal)}',f'{int(r.empty_abnormal)}',f'{int(r.positive_pixels):,}',f'{int(r.regions):,}',f'{int(r.tiny_regions):,}'])
 tabular('tab_d_sensitivity.tex','lrrrrr',['Mask','Abn./norm.','Empty abn.','Pos. pixels','Regions','Tiny'],rr)
 rr=[]
 for c,n in zip(co,names):
  r=risk[(risk.cohort==c)&(risk.canonical=='C20')].iloc[0]
  anyp=(f'{int(r.normal_alarmed)}/{int(r.normal_n)}' if pd.notna(r.normal_alarmed) else r'---')
  rr.append([n,f'{r.normal_bg_fpr_pct:.3f}',f'{r.abnormal_bg_fpr_pct:.3f}',anyp,f'{r.fixed_recall_pct:.2f}',f'{r.tiny_PRO_pct:.2f}'])
 tabular('tab_d_risk.tex','lrrrrr',['Block','N-FPR','A-FPR','Any/N','Recall','Tiny PRO'],rr)
 rr=[]
 for i,c0 in enumerate(co):
  k='C12' if i==3 else 'C20'
  for _,r in cat[cat.cohort==c0].iterrows():
   ci=r'---' if pd.isna(r.lo95) else f'[{r.lo95:+.3f}, {r.hi95:+.3f}]'
   rr.append([names[i],subst(r.category),k,f'{r.candidate_ap_pct:.3f}',f'{r.delta_vs_samebudget_pp:+.3f}',ci])
 # Four independently placeable tables so no unsplittable 40-row float is required.
 for i in range(4):
  tabular(f'tab_d_classes_{i+1}.tex','lllrrl',['Block','Category','Method',r'AP (\%)',r'$\Delta$ (pp)','95\\% CI (pp)'],rr[i*10:(i+1)*10])
if __name__=='__main__':
 for f0 in (fig1,fig2,fig3,fig4,fig5,fig6):f0()
 tables()
 print('Six vector figure pairs and seven booktabs fragments generated offline.')
