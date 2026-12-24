"""Mandatory private post-prediction runtime check, before the independent label handoff.

Validates resource provenance only. No label, mask or image accesses; scientific score code is untouched.
"""
import argparse
from pathlib import Path
from tools.task023 import common as c
from tools.task023_shared_gpu_v1.policy import BASE, POLICY, verify_bundle

def verify(root,expected):
    verify_bundle(expected)
    rp=c.inside(root,"resources.json")
    ip=c.inside(root,"prediction-index.json")
    idx=c.load(ip); att=c.load(c.inside(root,"attempt.json")); resource=c.load(rp)
    c.require(idx["resource_policy"]==POLICY and idx["producer_commit_sha"]==att["producer_commit_sha"]==BASE
              and idx["runtime_amendment_sha256"]==att["runtime_amendment_sha256"]==resource["runtime_amendment_sha256"]==expected
              and idx["resource_receipt_sha256"]==c.sha(rp) and resource["scientific_producer_commit_sha"]==BASE
              and resource["online_speed_claim"] is False and resource["shared_gpu"]["exclusive_timing_claim"] is False,
              "prediction/resource provenance")
    c.require(set(idx["runtime_class_seals"])==set(c.CL)==set(idx["class_seals"]),"partial shared-runtime seals")
    for k in c.CL:
        r=idx["runtime_class_seals"][k]; cr=idx["class_seals"][k]
        path=c.inside(root,k,"runtime-seal.json"); sc=c.inside(root,k,"class-seal.json")
        c.require(r==dict(path=k+"/runtime-seal.json",sha256=c.sha(path))
                  and cr==dict(path=k+"/class-seal.json",sha256=c.sha(sc))
                  and c.load(path)==dict(amendment_sha256=expected,class_seal_sha256=cr["sha256"]),
                  "class runtime/algorithm seal mismatch")
    return dict(prediction_index_sha256=c.sha(ip),resource_receipt_sha256=c.sha(rp),
                amendment_sha256=expected,scientific_producer_commit_sha=BASE,classes=len(c.CL))
if __name__=="__main__":
    import json
    a=argparse.ArgumentParser();a.add_argument("--prediction-root",required=True,type=Path)
    a.add_argument("--amendment-sha256",required=True);args=a.parse_args()
    print(json.dumps(verify(args.prediction_root,args.amendment_sha256),sort_keys=True))
