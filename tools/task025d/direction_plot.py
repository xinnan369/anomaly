"""Rebuild the external paired contrasts using only the nine public lamp-group rows."""
import csv,datetime as dt
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
D=Path(__file__).resolve().parents[2]
with (D/'results/task025d/directions.csv').open(encoding='utf-8',newline='') as stream:rows=list(csv.DictReader(stream))
assert len(rows)==9 and sum(int(r['formal_primary']) for r in rows)==1
out=D/'paper/task025d/figures';out.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'svg.fonttype':'none','pdf.fonttype':42,'svg.hashsalt':'task025d-9-lamp-groups'})
fig,(left,right)=plt.subplots(1,2,figsize=(7.4,3.62),gridspec_kw={'width_ratios':[1.08,1]},sharey=True)
teal='#08685f';ochre='#9d4b19';gray='#526572';primary='#e5f1ec';y=list(reversed(range(len(rows))))
lp=next(t for t,r in zip(y,rows) if r['formal_primary']=='1')
for ax in (left,right):
 ax.axhspan(lp-.46,lp+.46,color=primary,zorder=0);ax.grid(axis='x',color='#e8ebea',lw=.6);ax.set_axisbelow(True);ax.tick_params(length=0);ax.spines[['top','left','right']].set_visible(False);ax.spines['bottom'].set_color('#a3aeb1')
left.set_yticks(y,[f"{r['lights']} / {r['rotation']}"+(' *' if r['formal_primary']=='1' else '') for r in rows]);left.set_ylabel('Lights / rotation'); left.get_yticklabels()[3].set_fontweight('bold')
for v,r in zip(y,rows):
 pair=(float(r['C_minus_B_AP_pp']),float(r['C_minus_Full_AP_pp']))
 left.plot(pair,[v,v],color='#b6c2c3',lw=1,zorder=1);left.scatter(pair[0],v,s=27,color=teal,zorder=3);left.scatter(pair[1],v,s=25,marker='D',facecolor='white',edgecolor=ochre,zorder=3)
 x=[float(r[k]) for k in ('B_pct','C_pct','Full_pct')];right.plot([min(x),max(x)],[v,v],color='#a7b7b6',lw=.9);right.scatter(x[0],v-.13,marker='s',c=gray,s=18);right.scatter(x[1],v,c=teal,s=25);right.scatter(x[2],v+.13,marker='D',facecolor='white',edgecolors=ochre,s=23)
left.axvline(0,color='#414c50',lw=.8);left.set(xlim=(-.26,.34),xticks=[-.2,-.1,0,.1,.2,.3],xlabel='Difference in macro pixel AP (pp)');right.set(xlim=(5.4,8.35),xticks=[5.5,6,6.5,7,7.5,8],xlabel='Macro pixel AP (%)');left.set_ylim(-.65,8.65)
left.set_title('a   Paired differences',loc='left',fontweight='bold',fontsize=9);right.set_title('b   Absolute AP',loc='left',fontweight='bold',fontsize=9)
def sym(color,m,label,open_=False):return Line2D([],[],color=color,linestyle='none',marker=m,markersize=5,markerfacecolor='white' if open_ else color,label=label)
left.legend(handles=[sym(teal,'o','C minus B'),sym(ochre,'D','C minus Full',True)],loc='upper left',bbox_to_anchor=(0,-.22),frameon=False,ncol=2,fontsize=7.6,handletextpad=.25,columnspacing=.9)
right.legend(handles=[sym(gray,'s','B'),sym(teal,'o','C'),sym(ochre,'D','Full',True)],loc='upper left',bbox_to_anchor=(0,-.22),frameon=False,ncol=3,fontsize=7.6,handletextpad=.25,columnspacing=1.25)
fig.subplots_adjust(left=.12,right=.977,bottom=.25,top=.90,wspace=.16)
fig.savefig(out/'fig08_lamp_groups.svg',metadata={'Date':'2027-01-01','Creator':'Public aggregate reconstruction'})
fig.savefig(out/'fig08_lamp_groups.pdf',metadata={'CreationDate':dt.datetime(2027,1,1,tzinfo=dt.timezone.utc),'ModDate':dt.datetime(2027,1,1,tzinfo=dt.timezone.utc),'Creator':'Public aggregate reconstruction'})
plt.close(fig)
