"""Additional efficiency figure for TASK-024 manuscript R1, CPU-only."""
from pathlib import Path
import csv, hashlib, json, statistics
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
R = Path(__file__).resolve().parents[2]
D = R / "results/task025d/inputs/r2cost"
OUT = R / "paper/task025d/figures"
def data(n):
    with (D/n).open(encoding="utf-8", newline="") as stream:return list(csv.DictReader(stream))
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":8.3, "pdf.fonttype":42, "svg.fonttype":"none", "svg.hashsalt":"task024-r1"})
loco=data("leave-one-class-out.csv")
stages=data("stage-diagnostics-seconds.csv")
audit=json.loads((D/"audit.json").read_text())
assert len(loco)==10 and len(stages)==50
c="#007D8C"; b="#D17B2D"; gray="#777777"; dark="#253B44"
fig,(ax,bx)=plt.subplots(1,2,figsize=(7.3,3.45),gridspec_kw={"width_ratios":[1.12,1]})
labels=[r["category"] for r in loco]; y=np.arange(len(labels))
x=np.array([float(r["saving_pct"]) for r in loco]); z=np.array([float(r["leave_out_saving_pct"]) for r in loco])
ax.axvline(30,color=gray,ls="--",lw=1.0)
ax.axvline(audit["saving_pct"],color=dark,ls=":",lw=1.3)
ax.text(30,.15,"Target",va="bottom",ha="left",color=gray,fontsize=7)
ax.scatter(x,y-.12,s=23,color=c,marker="o",label="Within category",zorder=5)
ax.scatter(z,y+.12,s=25,facecolor="white",edgecolor=b,marker="D",lw=1.2,label="Omit category",zorder=5)
ax.set_yticks(y,labels);ax.invert_yaxis();ax.set_xlim(28,47);ax.set_xlabel("Reduction vs B40 (%)");ax.set_title("(a) Robustness across categories",loc="left",fontweight="bold",fontsize=9)
ax.legend(fontsize=7.1,loc="center left",frameon=True,framealpha=1,edgecolor="#dddddd")
keys=("io","preprocess","transfer","encode","reference","match","fusion","sort")
names=("RGB read","Preprocess","Transfer","Encode","Reference","Match","Fusion","Sort")
means={m:[statistics.mean(float(r[k]) for r in stages if r["method"]==m) for k in keys] for m in ("C20","B40")}
yy=np.arange(len(keys))
bx.barh(yy-.18,means["C20"],.32,color=c,label="C20")
bx.barh(yy+.18,means["B40"],.32,color=b,label="B40")
bx.set_yticks(yy,names);bx.invert_yaxis();bx.set_xlim(0,47);bx.set_xlabel("Separate probe mean (s/specimen)");bx.set_title("(b) Stage diagnostics",loc="left",fontweight="bold",fontsize=9);bx.legend(fontsize=8,loc="lower right",frameon=True,edgecolor="#dddddd")
for axes in (ax,bx):
    axes.spines[["top","right"]].set_visible(False);axes.grid(axis="x",color="#eeeeee",lw=.65);axes.set_axisbelow(True);axes.tick_params(length=3,color="#b0b0b0")
fig.subplots_adjust(left=.118,right=.982,top=.9,bottom=.16,wspace=.53)
stem=OUT/"fig07_cost_detail"
fig.savefig(stem.with_suffix(".pdf"),metadata={"CreationDate":None,"ModDate":None,"Creator":"TASK-024 aggregate plot"})
fig.savefig(stem.with_suffix(".svg"),metadata={"Date":None,"Creator":"TASK-024 aggregate plot"})
plt.close(fig)
print(json.dumps({"source_sha256":{name:sha(D/name) for name in ("leave-one-class-out.csv","stage-diagnostics-seconds.csv","audit.json")},"class_saving_pct":[float(x.min()),float(x.max())],"leave_one_out_pct":[float(z.min()),float(z.max())],"stage_keys":list(keys),"stage_probe_means":means,"output_sha256":{ext:sha(stem.with_suffix(ext)) for ext in (".pdf",".svg")}},indent=2))
