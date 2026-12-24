"""Materialize/audit the resource-only derivative against the exact, unmodified frozen predictor.

Usage: python -B tools/task023_shared_gpu_build_v1.py [--write] (CPU; no dataset).
Default checks the installed source and release manifest. --write creates new files only.
"""
import argparse,hashlib,json
from pathlib import Path
BASE="37173f5525f5bb9803bf1966cf1b1c9630539337"
PRED="1729b3410f490985f75dee3665b1a33e68a1bbb165d18b1852931eedb4073566"
SESS="8edd0c2a82b0586fe298046c61d9f0d2afe8d4b4fa6956bd669041b6b6cddbff"
def h(x):return hashlib.sha256(x).hexdigest()
def once(s,src,dst):
    if s.count(src)!=1:raise ValueError("unexpected frozen source context: "+src[:35])
    return s.replace(src,dst)
def derive(raw):
    if h(raw)!=PRED:raise ValueError("unknown frozen predictor SHA-256")
    s=raw.decode("utf8")
    s=once(s,"from .common import ","from tools.task023.common import ")
    s=once(s,"from .experiment import Session,canonical,map_class",
        "from tools.task023.experiment import canonical,map_class\n"
        "from .policy import SharedSeenSession as Session, verify_bundle, snapshot")
    s=once(s,"def entry(args):\n","def entry(args):\n"
        "    runtime=verify_bundle(args.amendment_sha256)\n"
        "    first_resource_read=snapshot()  # admission before consuming the sole attempt\n")
    s=once(s,"    binding=dict(producer_commit_sha=", "    binding=dict(runtime_amendment_sha256=runtime,producer_commit_sha=")
    s=once(s,"classes[c]=verify_class(folder,c,order,binding);continue",
        "classes[c]=verify_class(folder,c,order,binding)\n"
        "                require(load(inside(q,'runtime-seal.json'))==dict(amendment_sha256=runtime,"
        "class_seal_sha256=sha(q/'class-seal.json')),'class resource runtime changed');continue")
    s=once(s,"            save(q/'class-seal.json',rec);classes[c]=verify_class(folder,c,order,binding)",
        "            save(q/'class-seal.json',rec);classes[c]=verify_class(folder,c,order,binding)\n"
        "            save(q/'runtime-seal.json',dict(amendment_sha256=runtime,class_seal_sha256=sha(q/'class-seal.json')))")
    s=once(s,"        save(folder/'resources.json',s.resource())",
        "        save(folder/'resources.json',dict(**s.resource(),admission=first_resource_read,"
        "runtime_amendment_sha256=runtime,scientific_producer_commit_sha=s.producer))")
    s=once(s,"             producer_commit_sha=s.producer,freeze_sha256=args.freeze_sha256,source_catalog_sha256=args.catalog_sha256,\n             diagnostic_seals",
        "             runtime_amendment_sha256=runtime,resource_policy='task023-shared-gpu-v1',"
        "resource_receipt_sha256=sha(folder/'resources.json'),\n"
        "             runtime_class_seals={c:dict(path=f'{c}/runtime-seal.json',sha256=sha(folder/c/'runtime-seal.json')) for c in CL},\n"
        "             producer_commit_sha=s.producer,freeze_sha256=args.freeze_sha256,source_catalog_sha256=args.catalog_sha256,\n             diagnostic_seals")
    s=once(s,"    a.add_argument('--resume',action='store_true');entry(a.parse_args())",
        "    a.add_argument('--amendment-sha256',required=True)\n    a.add_argument('--resume',action='store_true');entry(a.parse_args())")
    return s.encode("utf8")
def binding(root,pred):
    d=root/"tools/task023_shared_gpu_v1"
    if h((root/"tools/task023/experiment.py").read_bytes())!=SESS:raise ValueError("frozen Session changed")
    fs={"__init__.py":h((d/"__init__.py").read_bytes()),"policy.py":h((d/"policy.py").read_bytes()),"predict.py":h(pred)}
    v=dict(schema="task023-shared-gpu-v1",scientific_producer_commit_sha=BASE,
           frozen_predict_sha256=PRED,frozen_session_sha256=SESS,module_sha256=fs,headroom_MiB=4096,timing_claim=False)
    return (json.dumps(v,sort_keys=True,indent=2)+"\n").encode("utf8")
def main():
    pa=argparse.ArgumentParser();pa.add_argument("--write",action="store_true");args=pa.parse_args()
    root=Path(__file__).resolve().parents[1]
    pred=derive((root/"tools/task023/predict.py").read_bytes())
    manifest=binding(root,pred)
    for p,data in [(root/"tools/task023_shared_gpu_v1/predict.py",pred),
            (root/"results/backbones_baselines/shared-gpu-v1/binding.json",manifest)]:
        if args.write:
            p.parent.mkdir(parents=True,exist_ok=True)
            with p.open("xb") as f:f.write(data)
        if p.read_bytes()!=data:raise ValueError("derived artifact mismatch: "+p.name)
    print("DERIVATION_PASS",h(manifest))
if __name__=="__main__":main()
