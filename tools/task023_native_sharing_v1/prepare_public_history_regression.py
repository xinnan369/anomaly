"""Populate only the 19 frozen public archive tables and fetch exactly 68 parent source blobs.
The separate Git workspace is initialized with two authorized shallow tree-only commits.
No original checkout modification, data, labels, weights or prediction artifacts.
"""
from pathlib import Path
import sys,subprocess,hashlib,json,shutil,os
R='7f2f699c7aa3148b0a4c91474643d1e13b885aaf'
P='b8913c5bb90ddf9ed7316e0b21284f7ec98eebe9'
def h(x):return hashlib.sha256(x).hexdigest()
root,source=map(Path,sys.argv[1:])
def git(*args):return subprocess.check_output(['git','-C',str(root),*args])
def show(ref,path):return git('show',ref+':'+path)
def oid(ref,path):return git('rev-parse',ref+':'+path).decode().strip()
assert git('rev-parse',R).decode().strip()==R and git('rev-parse',P).decode().strip()==P
prefix='results/backbones_baselines/archive/'
mraw=show(R,prefix+'manifest.json');m=json.loads(mraw)
assert m['parent']==P and len(m['output_sha256'])==19 and len(m['source_sha256'])==68
names=[(R,prefix+n,d)for n,d in m['output_sha256'].items()]+[(P,n,d)for n,d in m['source_sha256'].items()]
assert len(names)==87 and all(p.startswith('results/') and '..'not in Path(p).parts for _,p,_ in names)
oids=sorted({oid(ref,p)for ref,p,_ in names})
# Exact object IDs only. GitHub supports fetch-want for these reachable blobs on the pinned trees.
r=subprocess.run(['git','-C',str(root),'fetch','--no-tags','--filter=blob:none','origin',*oids],stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=120)
print('EXACT_BLOB_BATCH',r.returncode,'unique',len(oids),flush=True)
if r.returncode:
 # Keep failure evidence; individual git show remains exact and uses the same partial-clone promisor.
 (root/'public-blob-batch.failure.log').write_bytes(r.stderr)
archive=root/prefix;archive.mkdir(parents=True,exist_ok=False)
(archive/'manifest.json').write_bytes(mraw)
size=0
for i,(ref,p,expected)in enumerate(names,1):
 b=show(ref,p);assert h(b)==expected
 size+=len(b)
 if ref==R:
  rel=Path(p).relative_to(prefix);assert len(rel.parts)==1;(archive/rel).write_bytes(b)
 if i%10==0:print('PUBLIC_SHA_VERIFIED',i,flush=True)
for n in ('tools/task023/audit_history.py','tests/task023/test_history.py'):
 s=source/n;d=root/n;d.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(s,d);assert h(s.read_bytes())==h(d.read_bytes())
with (root/'public-history-input-receipt.json').open('x',encoding='utf-8')as f:json.dump(dict(status='PASS_PUBLIC_ARCHIVE_BYTES',parent=P,archive_ref=R,outputs_verified=19,parent_sources_verified=68,bytes=size,manifest_sha256=h(mraw),source_code_sha256=h((root/'tools/task023/audit_history.py').read_bytes()),test_code_sha256=h((root/'tests/task023/test_history.py').read_bytes()),no_private_data=True),f,indent=2)
print('PUBLIC_ARCHIVE_READY',size,flush=True)
