"""Render publication-safe SVGs. No datum is drawn when no observations exist."""
import argparse, html, json
from pathlib import Path
from .design import CLASSES,METHODS,BUDGET
def export(out,observed=None):
    out.mkdir(parents=True,exist_ok=True)
    def txt(x,y,s,size=16,col="#234452",bold=False):
        return f'<text x="{x}" y="{y}" fill="{col}" font-size="{size}" font-weight="{700 if bold else 400}">{html.escape(str(s))}</text>'
    def line(x,y,z,t,c="#bed0d4",width=1):
        return f'<line x1="{x}" y1="{y}" x2="{z}" y2="{t}" stroke="{c}" stroke-width="{width}"/>'
    def rect(x,y,w,h,fill):return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="5" fill="{fill}"/>'
    def svg(name,h,title,desc,more):
        z=f'<svg xmlns="http://www.w3.org/2000/svg" width="900" height="{h}" viewBox="0 0 900 {h}" role="img"><title>{title}</title><desc>{desc}</desc><rect width="900" height="{h}" fill="#f5f8f6"/><g font-family="DejaVu Sans, Arial, sans-serif">'+txt(32,32,"VICAD-Syn   /   TASK-022",13,"#3d6261",True)+txt(32,69,title,26,"#173e43",True)+more+'</g></svg>\n'
        (out/name).write_text(z,encoding="utf-8")
    a=txt(32,104,"ONE synthetic object, ONE camera view, SIX registered RGB observations.")+line(32,121,868,121)
    for i,tag in enumerate(("All spots","Bottom","Right","Top","Left","Global")):
        x=32+i*141;a+=rect(x,145,128,63,"#dbece8")+txt(x+10,169,"image_"+str(i),14,"#306460",True)+txt(x+10,192,tag)
    a+=txt(32,250,"Half-patch phases: O (0,0)   H (7,0)   V (0,7)   D (7,7) at 448 pixels.")+txt(32,285,"C12: fit 3 pairs using 18 normal references; one OD and one HV per pair.")+txt(32,318,"Pool selected same-light, same-phase matches per object; no auxiliary inputs.")+txt(32,357,"Prediction → hash seal for every class → official labels and union masks for scoring.",15,"#456463")
    svg("01-six-observations.svg",390,"Six observations, one specimen","Schema only; not a data sample.",a)
    a=txt(32,100,"Pixel AP differences, percentage points · point [two-sided 97.5% interval]",15)+line(32,116,865,116)
    a+=txt(32,145,"Class",16,bold=True)+txt(350,145,"C12 – B12",16,bold=True)+txt(620,145,"C12 – B24",16,bold=True)
    for j,c in enumerate(CLASSES):
        y=177+j*29;a+=txt(32,y,c,15)
        for x,key in ((350,"C12-B12"),(620,"C12-B24")):
            cell="Not run"
            if observed and observed.get("main"):
                k=observed["main"]["contrasts_pp"][key]["by_class"][c];cell="Undefined" if k["adjusted97_5"] is None else "%.3f [%.3f, %.3f]"%(k["point"],*k["adjusted97_5"])
            a+=txt(x,y,cell,15,"#5b746f")
    a+=line(32,456,865,456)+txt(32,486,"No marker, bar or zero is substituted for an unobserved contrast.",14)
    svg("02-class-effects.svg",512,"Classwise paired effects","Two preregistered contrast columns. Missing values are not zero.",a)
    a=txt(32,103,"Counts are deployment-equivalent query encodings per specimen, NOT measured time.",15)
    for j,m in enumerate(METHODS):
        y=138+32*j;a+=txt(35,y+14,m,15,bold=True)+rect(115,y,BUDGET[m]*15,15,"#36877e")+txt(129+BUDGET[m]*15,y+14,BUDGET[m],15)
    a+=txt(34,354,"Sensitivity cache: 24 actual encodings per public item if run; 8/20 directions share scores.",15)
    for i,key in enumerate(("mse_C12/mse_R12","mse_C12/mse_B12","expected_C/expected_R")):
        value="Not measured"
        if observed and observed.get("main"):
            v=observed["main"]["ratios_of_equal_class_means"][key];value="Undefined" if v["ordinary95"] is None else "%.4f [%.4f, %.4f]"%(v["point"],*v["ordinary95"])
        a+=txt(34,395+27*i,key.replace("mse_","Pixel MSE ").replace("/","  /  ")+"    "+value,15)
    svg("03-budget-and-error.svg",474,"Encoding budget vs. approximation error","Protocol encoding counts and explicitly separate empirical error estimates.",a)
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--out",type=Path,required=True);p.add_argument("--summary",type=Path);a=p.parse_args()
    export(a.out,json.loads(a.summary.read_text()) if a.summary else None)
