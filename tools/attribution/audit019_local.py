"""Optional read-only verification on the authorized score host. No source test data."""
from pathlib import Path
import json
env=Path('/mnt/e/date/task-019-env-fd34f5a')
if not __debug__:
    raise RuntimeError("assertions required")
from tools.attribution import phase_run as r,e3_prepare as p
d=r.ART/'e3-v1'
root=Path('/mnt/e/date/task-019-e3-7888684517')
assert r.read(root/"manifest.json")==r.read(d/"reservation.json")
assert (env/'e3-launch.exit').read_text()=='0'
count=0
for c in r.CLASSES:
 expected=r.read(d/(c+'-private-hashes.json'))
 seal=r.read(d/(c+'-seal.json'))
 expected["predictions.json"]=seal["sha256"]
 for k,v in seal["files"].items():expected[k+".npy"]=v
 for k,v in r.read(d/(c+'-score.json'))["calls"].items():expected[k+".jsonl.gz"]=v["ledger_sha256"]
 for name,h in expected.items():
  assert p.digest(root/c/name)==h,(c,name)
  count+=1
events=[json.loads(line) for line in (root/'events.jsonl').read_text().splitlines()]
assert max(i for i,v in enumerate(events) if v.get('event')=='sealed')<min(i for i,v in enumerate(events) if v.get('role') in ('targets','weights'))
print(count,len(events),sum(v.get('event')=='sealed' for v in events),sum(v.get('event')=='evaluated' for v in events))
print(r.read(d/'costs.json')[-1])
print('manifest, private hashes, ordering OK')
import numpy as np

from tools.attribution.phase_evaluation import METHODS
sc=r.read(d/'summary.json')
blocks=[]
for c in r.CLASSES:
 f=root/c/'draws.npz'
 assert p.digest(f)==r.read(d/(c+'-private-hashes.json'))['draws.npz']
 with np.load(f,allow_pickle=False) as v:
  x={k:v[k] for k in v.files}
 for m in METHODS:
  assert np.array_equal(x[m+'_official30'],x[m+'_pro30'])
  assert not x[m+'_trigger'].any()
  assert all(z.shape==(10001,) and np.isfinite(z).all() for z in x.values())
 blocks.append(x)
peak=0
def check(sample,triplet,adjusted=False):
 global peak
 t=np.quantile(sample[1:],[1/240,239/240] if adjusted else [.025,.975],method='linear')
 vals=[sample[0],*t]
 peak=max(peak,float(np.max(np.abs(np.asarray(triplet)-vals))))
def a(m,k):return np.mean([x[m+'_'+k] for x in blocks],axis=0)
for k,v in r.read(d/'macro.json').items():check(a(*k.split('/')),v)
for m in ('B','B40','P'):
 for adj in [True,False]:
  check(100*(a('C20','AP')-a(m,'AP')),sc['main']['C'+m]['adjusted' if adj else 'ordinary'],adj)
for k,v in sc['guard_intervals'].items():check(100*(a('C20',k)-a('P',k)),v)
for k,v in sc['comparisons'].items():
 i,j=('Cflip','B') if k=='Cflip-B' else ('C20',k)
 check(100*(a(i,'AP')-a(j,'AP')),v)
assert peak<1e-10
print(peak,len(blocks[0]),len(blocks))
