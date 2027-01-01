"""Inspect every final PDF page via Poppler, PIL, and BibTeX logs. No downloads."""
import argparse,csv,hashlib,json,re,subprocess,tempfile,platform
from pathlib import Path
from PIL import Image,ImageOps,ImageDraw,ImageChops
from pypdf import PdfReader
ROOT=Path(__file__).resolve().parents[2];D=ROOT/'results/task025d';P=ROOT/'paper/task025d'
def run(cmd):return subprocess.check_output(cmd,stderr=subprocess.STDOUT)
def sha(b):return hashlib.sha256(b).hexdigest()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--build',type=Path,required=True);ap.add_argument('--render',type=Path,help='intermediate images: use outside repo');o=ap.parse_args()
 if o.render and (o.render.resolve()==ROOT or ROOT in o.render.resolve().parents):raise ValueError('Render outside the public repository')
 folder=o.render if o.render else Path(tempfile.mkdtemp(prefix='task025d-pages-'));folder.mkdir(parents=True,exist_ok=True)
 pdf=P/'main.pdf';br=o.build; tex=''.join(x.read_text(encoding='utf-8') for x in [P/'main.tex',*sorted((P/'sections').glob('*.tex'))])
 bib=(P/'references.bib').read_text(encoding='utf-8')
 cites={k.strip() for group in re.findall(r'\\cite\{([^}]+)\}',tex) for k in group.split(',')};entries=re.findall(r'@\w+\{([\w-]+),',bib)
 assert len(entries)==len(set(entries))==41 and cites==set(entries)
 blg=(br/'main.blg').read_text(errors='replace');log=(br/'main.log').read_text(errors='replace')
 assert 'Warning--' not in blg and not re.search(r'Overfull \\[hv]box|There were undefined|undefined (references|citations)|LaTeX Warning: Reference.*undefined',log)
 assert pdf.read_bytes()==(br/'main.pdf').read_bytes();bbl=(br/'main.bbl').read_text(errors='replace')
 assert set(re.findall(r'\\bibitem\{([^}]+)\}',bbl))==cites
 r=PdfReader(pdf);aux=(br/'main.aux').read_text(errors='replace')
 labels={k:(n,p) for k,n,p in re.findall(r'\\newlabel\{([^}]+)\}\{\{([^}]+)\}\{(\d+)\}',aux)};refs=set(re.findall(r'\\(?:eqref|ref)\{([^}]+)\}',tex));assert refs<=labels.keys()
 run(['pdftoppm','-r','110','-png',str(pdf),str(folder/'page')])
 imgs=sorted(folder.glob('page-*.png'),key=lambda x:int(x.stem.split('-')[-1]));assert len(imgs)==len(r.pages)
 reports=[];sheets=[]
 for i,(page,f) in enumerate(zip(r.pages,imgs),1):
  with Image.open(f) as im:
   g=im.convert('L');bbox=ImageOps.invert(g).point(lambda x:255 if x>30 else 0).getbbox()
   assert bbox and min(bbox[:2])>8 and bbox[2]<g.width-8 and bbox[3]<g.height-8
   text=page.extract_text();assert len(text.strip())>80 and '??' not in text
   head=' '.join(text.splitlines()[0].split())[:105]
   reports.append(dict(page=i,media_box_pt=[round(float(x),2) for x in page.mediabox],raster_px=list(im.size),ink_box_px=list(bbox),text_chars=len(text),first_text=head,labels=[k for k,(_,p) in labels.items() if int(p)==i],page_raster_sha256=sha(f.read_bytes())))
   thumb=im.convert('RGB');thumb.thumbnail((340,475));sheets.append(thumb.copy())
 for j in range(0,len(sheets),4):
  canvas=Image.new('RGB',(700,990),'#d1d5d8');pen=ImageDraw.Draw(canvas)
  for k,img in enumerate(sheets[j:j+4]):
   x=6+(k%2)*348;y=4+(k//2)*490;canvas.paste(img,(x,y+14));pen.text((x+3,y),f'Page {j+k+1}',fill='black')
  canvas.save(folder/f'overview-{j//4+1}.png')
 out=dict(pdf_sha256=sha(pdf.read_bytes()),bytes=len(pdf.read_bytes()),page_count=len(r.pages),citation_keys=len(cites),bibliography_bibitems=len(entries),referenced_labels=sorted(refs),figure_labels={k:v for k,v in labels.items() if k.startswith('fig:')},table_labels={k:v for k,v in labels.items() if k.startswith('tab:')},pages=reports,rendered_with=run(['pdftoppm','-v']).decode(errors='replace').splitlines()[0],build_log_advisories=[l for l in log.splitlines() if 'Warning' in l],qa_scope='page render/nonblank/ink within page and citations; separate visual review in page-review.md')
 assert len(out['figure_labels'])==8 and len(out['table_labels'])==5
 (D/'pdf-check.json').write_text(json.dumps(out,indent=2,ensure_ascii=False)+'\n',encoding='utf-8',newline='\n')
 print({k:out[k] for k in ['page_count','pdf_sha256','bytes','citation_keys','rendered_with']})
if __name__=='__main__':main()
