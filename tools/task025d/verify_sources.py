"""Verify literal immutable source bytes available locally; never fetch commits or assets.

Use --source-repo for additional already authorized repository snapshots.
An absent sibling history is reported, not silently counted as a fresh reread.
"""
from pathlib import Path
import argparse,csv,hashlib,subprocess
R=Path(__file__).resolve().parents[2]
def get(repo,rev,path):
 p=subprocess.run(['git','--no-lazy-fetch','-C',str(repo),'cat-file','blob',rev+':'+path],capture_output=True)
 return None if p.returncode else p.stdout
def main():
 p=argparse.ArgumentParser();p.add_argument('--source-repo',action='append',type=Path,default=[]);p.add_argument('--require-all',action='store_true');a=p.parse_args()
 with (R/'results/task025d/source-index.csv').open(encoding='utf-8',newline='') as f:rows=list(csv.DictReader(f))
 totals={'source_git_blob':0,'literal_input_copy':0,'immutable_record_only':0};missing=[]
 for r in rows:
  b=None
  for root in [R,*a.source_repo]:
   b=get(root,r['commit'],r['path'])
   if b is not None:break
  tag='source_git_blob'
  if b is None and r['local_designation'].startswith('results/task025d/inputs/') and not r['local_designation'].endswith('/eye-class-ap.csv'):
   b=(R/r['local_designation']).read_bytes();tag='literal_input_copy'
  if b is None:tag='immutable_record_only';missing.append(r['path'])
  else:assert len(b)==int(r['bytes']) and hashlib.sha256(b).hexdigest()==r['sha256'],r['path']
  totals[tag]+=1
 print('Checked immutable source index:',len(rows),totals)
 if missing:print('Unavailable inputs not freshly re-opened: '+', '.join(missing))
 if a.require_all and missing:raise SystemExit(2)
if __name__=='__main__':main()
