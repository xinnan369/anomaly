import argparse, hashlib, json
from pathlib import Path
import numpy as np
import torch
parser=argparse.ArgumentParser(description='Read-only TASK-021 V2 failed-fit isolation')
for key in ('repo','rgb','inputs','fit_output'):
    parser.add_argument(key,type=Path)
args=parser.parse_args()
repo=args.repo
from tools.attribution.efficiency_assets import Assets
from tools.attribution import efficiency_runtime as v1, efficiency_v2_runtime as r
p=args.fit_output
if (p/'diagnostic.json').exists():
    raise FileExistsError('diagnostic.json already exists; do not overwrite')
a=Assets(repo,args.rgb,args.inputs)
torch.set_num_threads(4)
torch.backends.cuda.matmul.allow_tf32=False
c,j='Bird',0
archive=a._archive_path('fit',c,f'{c}-{j}-lights.npz')
def err(x,y):
    z=np.abs(x-y)
    return dict(lamp_max_abs=float(z.max()),grid_mean_max_abs=float(np.max(np.abs(x.mean(0)-y.mean(0)))))
results=[]
with np.load(archive,allow_pickle=False) as historical:
    for s in range(4):
        bank=r.v1.bank_path(p/'B40',j,s)
        arr=np.load(bank,allow_pickle=False)
        z=torch.from_numpy(arr).cuda()
        unit=v1.unit(z)
        h=v1.match(unit,unit,a.gammas(c,j)[s],loo=True)[0][0]
        hist=historical[str(s)][0]
        data=[r.Feature(j,s,l,f) for l,f in enumerate(z[0])]
        block=r.Block(j,s,tuple(range(10)),tuple(z.shape),a.gammas(c,j)[s],bank.stat().st_size,'')
        minimum=r.actual_match(data,block,z[[*range(1,18),1]],[r.key(f) for f in data])[0][0]
        preserve_cols=r.actual_match(data,block,z[[1,*range(1,18)]],[r.key(f) for f in data])[0][0]
        cross=err(minimum,h)
        results.append(dict(phase=s,fp16_bank_payload_matches_historical=hashlib.sha256(arr.tobytes()).hexdigest()==a._design(c)[j]['bank'][s]['sha256'],
            full18_loo_vs_fit_archive=err(h,hist),frozen_v2_sentinel_vs_full18_loo=cross,
            sentinel_only_reference_columns_preserved_vs_full18_loo=err(preserve_cols,h),
passes_frozen_fit_lamp_gate=cross['lamp_max_abs']<=v1.GRID_TOL))
out=dict(label='V2 failed-fit isolation only, no RGB encode and no development',category=c,view=j,
         phases=results,first_failed_phase=next(q['phase'] for q in results if not q['passes_frozen_fit_lamp_gate']))
with (p/'diagnostic.json').open('x') as f:
    json.dump(out,f,indent=2,allow_nan=False)
print(json.dumps(out))
