"""CPU-only independent checks on exported aggregates, paper, vector assets and file digests.
Run from the repository root: python -B tools/task024/verify_paper.py [--manifest] .
No test labels, raw data, downloads, training, inference, or timing are used."""
from pathlib import Path
from collections import defaultdict
import argparse, csv, hashlib, json, re, math
from pypdf import PdfReader
def readcsv(p):
    with p.open(encoding='utf-8-sig',newline='') as fp:return list(csv.DictReader(fp))
def eq(x,y,eps=1e-8):assert math.isclose(float(x),float(y),abs_tol=eps,rel_tol=0),(x,y)
def validate(root,check_manifest=False):
    paper=root/"paper/task024"; evidence=root/"results/task024"; figs=evidence/"D/data"
    macro=readcsv(figs/"method-ap.csv"); effects=readcsv(figs/"ap-effects.csv")
    pp={(r["cohort"],r["display_method"]):float(r["pixel_ap_pct"]) for r in macro}
    methods=sorted({r['cohort'] for r in macro})
    assert len(methods)==4 and len(pp)==24
    table=(paper/"sections/results.tex").read_text("utf-8").partition(r"\begin{tabular}")[2].partition(r"\end{tabular}")[0]
    pairs=[x for x in table.splitlines() if '$-$B' in x or '$-$full' in x]
    assert len(pairs)==8
    ds=[("VICAD-B-H","C20-B"),("VICAD-B-H","C20-B40"),("VICAD-S-H","C20-B"),("VICAD-S-H","C20-B40"),("VICAD-S-N","C20-B"),("VICAD-S-N","C20-B40"),("Eyecandies","C20-B"),("Eyecandies","C20-B40")]
    for row,(cohort,contrast) in zip(pairs,ds):
        # Use the exact stored label spelling, not substring matching for B vs B40.
        rr=[r for r in effects if r['cohort'].replace(' ','').lower()==cohort.lower() and r['canonical_contrast']==contrast]
        assert len(rr)==1,(cohort,contrast,sorted(set(x['cohort'] for x in effects)))
        rr=rr[0]; a,b=contrast.split('-')
        norm=lambda v: 'Full' if v in {'B24','B40'} else ('C' if v in {'C12','C20'} else 'B')
        cv=rr['cohort']; data={r["canonical"]:float(r['pixel_ap_pct']) for r in macro if r["cohort"]==cv}
        def val(m):
            if m in data:return data[m]
            for r in macro:
                if r['cohort']==cv and (r['display_method']==m or r['canonical'].lower()==norm(m).lower()):return float(r['pixel_ap_pct'])
            raise KeyError((cv,m,data))
        eq(val(a)-val(b),rr['delta_pp'],1e-6)
        cols=row.split('&')[2:]
        nums=[float(z) for z in re.findall(r"[-+]?\d*\.?\d+",' '.join(cols).replace('$-$','-'))]
        truth=[float(rr[k]) for k in ('delta_pp','positive_classes','lo95','hi95','adjusted_lo','adjusted_hi')]
        assert len(nums)==6, (row,nums)
        for printed,expected in zip(nums,truth):eq(printed,expected,0.00005001)
        if b in ('B','B12'):assert float(rr['delta_pp'])>.2 and int(rr['positive_classes'])>=7 and float(rr['adjusted_lo'])>0
        else:assert float(rr['adjusted_lo'])>-.2
    tim=json.loads((evidence/"efficiency/audit.json").read_text())
    eq(tim["saving_pct"],42.783924,.000001);eq(tim["speed_ratio"],1.747761,.000001)
    eq(tim["ci_low_pct"],42.290331,.000001);eq(tim["ci_high_pct"],43.304867,.000001)
    eq(tim["bootstrap_seed"],420211);eq(tim["bootstrap_draws"],10000);assert tim["objects"]==59
    bib=(paper/"references.bib").read_text("utf-8");keys=set(re.findall(r'@\w+\{\s*([^,\s]+),',bib));tex='\n'.join(x.read_text('utf-8') for x in [paper/'main.tex',*sorted((paper/'sections').glob('*.tex'))]);cited={k.strip() for group in re.findall(r'\\cite\{([^}]+)\}',tex) for k in group.split(',')}
    assert keys==cited and len(keys)==25,(keys-cited,cited-keys)
    files=re.findall(r"\\figfile\{(figures/[^}]+)\}",tex);assert len(set(files))==7
    for name in files:
        assert (paper/name).is_file() and (paper/name).with_suffix('.svg').is_file()
        assert len(PdfReader(paper/name).pages)==1
    for match in re.findall(r"\\input\{([^}]+)\}",tex):assert (paper/(match+'.tex')).is_file(),match
    pdf=PdfReader(paper/"main.pdf");txt='\n'.join(pg.extract_text() or "" for pg in pdf.pages)
    assert len(pdf.pages)>=6 and len(txt)>15000 and "??" not in txt and "undefined" not in txt.lower()
    for key in ("Budgeted multi-illumination","Discussion","Conclusion","References","Declarations"):assert key.lower() in txt.lower(),key
    manifest=readcsv(evidence/"manuscript-sources.csv");assert len(manifest)==23 and len(set((r['commit'],r['path']) for r in manifest))==23
    for r in manifest:
        assert re.fullmatch(r'[a-f0-9]{64}',r['sha256']) and re.fullmatch(r'[a-f0-9]{40}',r['commit']) and re.fullmatch(r'[a-f0-9]{40}',r['git_blob'])
    if check_manifest:
        for line in (evidence/"SHA256SUMS.txt").read_text('utf-8').splitlines():
            sh,path=line.split("  ",1);assert re.fullmatch("[0-9a-f]{64}",sh) and not Path(path).is_absolute() and '..' not in Path(path).parts;assert hashlib.sha256((root/path).read_bytes()).hexdigest()==sh,path
    return {'primary_contrasts':8,'in_text_table_numeric_checks':48,'macro_cells':24,'records_in_separate_efficiency_audit':1475,'cited_bibliography_keys':len(keys),'vector_figure_pairs':len(files),'main_pdf_pages':len(pdf.pages),'pinned_source_records_E':len(manifest),'file_manifest_checked':check_manifest}
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('root',nargs='?',type=Path,default=Path('.'));ap.add_argument('--manifest',action='store_true'); args=ap.parse_args()
    print(json.dumps(validate(args.root.resolve(),args.manifest),indent=2))
