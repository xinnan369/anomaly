"""Hash literal Git blobs in the delivery delta. Manifest excludes itself by design. No filesystem search or network."""
import argparse,csv,hashlib,io,re,subprocess
from pathlib import Path
R=Path(__file__).resolve().parents[2];BASE='3586cfe34104afc1ec4cf14dc6c4100202cc1ddb'
M='results/task025d/SHA256SUMS.tsv'
EXACT={'README.md','reports/README.md','instructions/CURRENT_TASK.md','docs/RESEARCH_PROGRESS.md','docs/RESEARCH_DECISIONS.md','docs/ACCEPTANCE_LOG.md','instructions/TASK-025D.md','reports/TASK-025D-PAPER.md','tests/test_task025d.py'}
ROOTS=('paper/task025d/','results/task025d/','tools/task025d/')
def git(*args):return subprocess.check_output(['git',*args],cwd=R)
def paths(rev):
 args=['diff','--name-only','--diff-filter=ACMRT','-z'];args+=['--cached',BASE] if rev==':' else [BASE,rev]
 return sorted(git(*args).decode('utf-8').strip('\x00').split('\x00'))
def blob(rev,p):return git('show',(':'+p) if rev==':' else (rev+':'+p))
def make(rev):
 rows=[];text_privacy=re.compile(r'(?i)(?:\b[A-Z]:[\\/](?:Users|DATA|TASK025|资料归档)|/home/[a-z][a-z0-9_-]+/|github_pat_[a-zA-Z0-9_]{12,}|gh[pousr]_[A-Za-z0-9]{20,}|-----BEGIN [A-Z ]*PRIVATE KEY-----|account\.live\.com/)')
 for p in paths(rev):
  if p==M:continue
  assert p in EXACT or p.startswith(ROOTS),p
  ext=Path(p).suffix.lower();assert ext in {'.md','.tex','.pdf','.bib','.csv','.tsv','.json','.py','.svg'} or Path(p).name=='.gitattributes',p
  b=blob(rev,p)
  if ext!='.pdf':
   s=b.decode('utf-8-sig')
   if text_privacy.search(s):raise ValueError('unexpected private path/credential pattern in '+p)
  else:
   assert p=='paper/task025d/main.pdf' or re.fullmatch(r'paper/task025d/figures/fig\d{2}_[a-z_]+\.pdf',p)
  rows.append([p,str(len(b)),hashlib.sha256(b).hexdigest()])
 assert 'paper/task025d/main.pdf' in {r[0] for r in rows}
 buf=io.StringIO(newline='');w=csv.writer(buf,delimiter='\t',lineterminator='\n');w.writerow(['repository_path','bytes','sha256']);w.writerows(rows)
 return buf.getvalue().encode('utf-8'),len(rows)
def main():
 ap=argparse.ArgumentParser();g=ap.add_mutually_exclusive_group(required=True);g.add_argument('--staged',action='store_true',help='write index-based manifest; stage it separately');g.add_argument('--verify',metavar='REF',help='verify a commit or : for staged index')
 o=ap.parse_args()
 rev=':' if o.staged else o.verify;data,n=make(rev)
 if o.staged:(R/M).write_bytes(data)
 elif blob(rev,M)!=data:raise ValueError('Manifest mismatch; wrong commit or modified content')
 print(f'{n} changed blobs covered; manifest excludes itself; allowed public release paths/format/privacy patterns PASS.')
if __name__=='__main__':main()
