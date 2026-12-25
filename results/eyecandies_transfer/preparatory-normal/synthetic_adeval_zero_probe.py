"""ADEval normal-resource probe canary using ONLY synthetic ramp inputs and artificial masks."""
import json,sys, warnings
from pathlib import Path
import numpy as np
sys.path.insert(0,sys.argv[1])
from tools.attribution.phase_revised_metrics import region_histograms_bound, MetricBlocked
from tools.task022.statistics import metrics
a=np.arange(224*224,dtype=np.float32).reshape(224,224)/(224*224)
z=np.stack([a,a]).astype(np.float32)
try_low=np.zeros(z.shape,bool);try_low[1,0:4,0:4]=True
receipt={}
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter('always')
    try: region_histograms_bound(z[:,None],try_low[:,None],"cpu",receipt=receipt)
    except MetricBlocked as exc: failure=str(exc)
    else: raise RuntimeError("synthetic zero region did not reproduce")
assert receipt['official_30_finite'] is False and receipt['0.3']['reference']==0 and receipt['0.3']['actual']==0
assert any("invalid value encountered in scalar divide" in str(x.message) for x in w)
# deterministic one artificial positive at maximum score, guaranteed high-score region
m=np.zeros(z.shape,bool);m[1].flat[int(np.argmax(z[1]))]=True
receipt2={}
p,n,official=region_histograms_bound(z[:,None],m[:,None],"cpu",receipt=receipt2)
met,_=metrics(z,m,np.array([0,1]),float(z.max()),np.ones((1,2),np.int32))
assert met['aupro']['status']=='OK' and receipt2['official_30_finite'] and receipt2['official_30_abs_difference']<=1e-10
print(json.dumps(dict(status="PASS_SYNTHETIC_ZERO_DENOMINATOR_REPRODUCTION_AND_CONSTRUCTIVE_PROBE",synthetic_only=True,
    zero_region_failure=failure,official_zero_finite=receipt['official_30_finite'],zero_reference=receipt['0.3']['reference'],zero_histogram_integral=receipt['0.3']['actual'],
    first_positive_fixture='one artificial positive at deterministic flat argmax (fixed first-index tie rule); this is a backend canary, no real labels',
    constructive_official_finite=True,constructive_abs_difference=receipt2['official_30_abs_difference'],constructive_metric_status=met['aupro']['status'],
    formulas_changed=False,formal_scoring_gate_unchanged=True),indent=2,allow_nan=False))
