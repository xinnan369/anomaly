"""Auditor-side bridge of two independent, immutable proofs (original custody and amended runtime).

Run on custodian/operator side with deidentified proof paths. Emits an independently hashable
token and a fresh, pinned launch-lane builder. Does not read the real cohort, create a real
launch lane or start prediction. The old custody gate is not replaced by the new resource proof.
"""
import argparse,ast,hashlib,json,os
from pathlib import Path
A="47ab7747c368a43245624c0d8a9f00cda2dc0d1a7727d9889f257afb309477c4"
TOKEN="e52655924d3eed502355c96ce5adfe3b8ba8b34c322784b269750ce3d0ecad2b"
OLD="2f6b5c74f741052101d34d16b1ce313f688e444d68078486118e3d45d179dd1e"
BUILDER="a5b222c01e55e72ca50f1a34f680746ea68bf68385214991478578838f1c6e80"
INTAKE="9a2f8b81ce56e0194790564fa0f0b1c6b98ce68b097f72449802b4f4b9925435"
PROBE="a1c414db78a40e33e7d3d6c50a88776a6b9bd36401a497574eb6a5334b50cb4f"
def h(x):return hashlib.sha256(x).hexdigest()
def canonical(v):return (json.dumps(v,sort_keys=True,separators=(",",":"))+"\n").encode()
def ck(v,why):
 if not v:raise ValueError(why)
def put(p,b):
 with p.open("xb") as f:f.write(b);f.flush();os.fsync(f.fileno())
 ck(p.read_bytes()==b,"output body mismatch")
def replace(s,x,y):
 ck(s.count(x)==1,"unexpected original lane-builder code");return s.replace(x,y)
def main():
 ap=argparse.ArgumentParser()
 for n in ("old-receipt","new-receipt","old-token","old-builder","output"):ap.add_argument("--"+n,type=Path,required=True)
 args=ap.parse_args();ob=args.old_receipt.read_bytes();nb=args.new_receipt.read_bytes();tb=args.old_token.read_bytes();bb=args.old_builder.read_bytes()
 ck(h(ob)==OLD and h(tb)==TOKEN and h(bb)==BUILDER,"prior frozen proof or lane builder differs")
 ori,new,tok=map(json.loads,(ob,nb,tb));o=new["observations"]
 ck(new["status"]==o["status"]=="SYNTHETIC_JOINT_PASS" and new["restricted_exit"]==0 and
    new["runtime_amendment_sha256"]==o["runtime_amendment_sha256"]==A,"amended canary did not pass")
 ck(new["scientific_attempts"]==o["scientific_attempts"]==0 and
    new["real_rgb_label_mask_weight_key_opened"] is o["real_images_masks_or_weights_opened"] is False and
    o["resources_scientific_waived"] is False and new["native_private_PID_net_mount_user_namespaces"] is True,
    "unexpected scope of amended preflight")
 ck(new["expected_objects_slots"]==[699,83880] and new["standin_pngs"]==2 and new["outside_verified_files"]==6
    and new["had_initial_outside_process_fd"] is True,"fixture scope changed")
 expected=(set(ori["observations"]["checks"])-{"frozen_exclusive_gpu_query"})|{"amended_shared_gpu_headroom"}
 ck(len(expected)==69 and set(o["checks"])==expected and all(x is True for x in o["checks"].values()),
    "original non-resource coverage changed")
 ck(set(new["postflight"])==set(ori["postflight"]) and len(new["postflight"])==5
    and all(x is True for x in new["postflight"].values()),"independent readback changed")
 ck(set(o["denials"])==set(ori["observations"]["denials"]),"restricted access matrix changed")
 m=new["runtime_manifest"];old=tok["runtime_manifest"]
 ck(m==dict(old,intake=INTAKE,joint_probe=PROBE),"unexpected isolation/helper changes")
 ck(new["preflight_gpu_free_MiB"]>=4096 and o["shared_gpu"]["free_MiB"]>=4096 and
    o["checks"]["cuda_synthetic_tensor_exact"] and o["device_peak_bytes"]>0,"GPU resource/effect check")
 out=args.output.absolute();ck(out.resolve()==out and not out.exists(),"fresh canonical output directory required")
 out.mkdir(mode=0o700)
 summary=dict(schema="task023-shared-gpu-amendment-gate-v1",status=new["status"],start=new["start"],end=new["end"],
     previous_receipt_sha256=OLD,amended_receipt_sha256=h(nb),runtime_amendment_sha256=A,
     unchanged_access_and_science_checks=68,new_shared_admission_checks=1,checks=69,postflight_checks=5,
     received_scope=[699,83880],mock_images=2,forbidden_mock_paths=6,mock_frozen_inputs=495,
     existing_nonresource_check_names_equal=True,runtime_manifest=m,shared_gpu=o["shared_gpu"],
     synthetic_cuda_peak_bytes=o["device_peak_bytes"],example_tensor_result=14,scientific_attempts=0,
     real_rgb_labels_masks_or_weights_read=False,online_speed_claim=False)
 evidence=canonical(summary);put(out/"synthetic-evidence.json",evidence)
 token=dict(schema="task023-restricted-runtime-acceptance-v1",status=new["status"],scientific_attempts=0,
     checks=69,review=6477809199,original_token_sha256=TOKEN,original_joint_receipt_sha256=OLD,
     raw_joint_receipt_sha256=h(nb),public_evidence_sha256=h(evidence),runtime_manifest=m,runtime_amendment_sha256=A)
 b=canonical(token);put(out/"joint-pass-token-shared-v1.json",b)
 s=bb.decode("utf8")
 s=replace(s,"token=u/'vicad-task-023-evaluator-handoff-v1'/'joint-pass-token-v16.json'",
    "prior=u/'vicad-task-023-evaluator-handoff-v1'/'joint-pass-token-v16.json'\n"
    " if h(prior)!='"+TOKEN+"':raise ValueError('historical custody canary changed')\n"
    " token=u/'vicad-task-023-evaluator-handoff-shared-v1'/'joint-pass-token-shared-v1.json'")
 s=replace(s,"if h(token)!='"+TOKEN+"'","if h(token)!='"+h(b)+"'")
 s=replace(s,"role['joint_isolation_receipt_sha256']!=t['raw_joint_receipt_sha256']",
    "not (role['joint_isolation_receipt_sha256']==t['original_joint_receipt_sha256']==json.loads(prior.read_bytes())['raw_joint_receipt_sha256']=='"+OLD+"') or t['runtime_amendment_sha256']!='"+A+"'")
 s=replace(s,"/'launcher-v2';helperbase=","/'launcher-shared-v1';helperbase=")
 s=replace(s,"u/'vicad-task-023-predict-source-view-v1';","u/'vicad-task-023-predict-source-view-shared-v1';")
 s=replace(s,"root=home/'task023-confined-predictor-v1';","root=home/'task023-confined-predictor-shared-v1';")
 ast.parse(s);put(out/"private-build-confined-launch-lanes-shared-v1.py",s.encode("utf8"))
 print(json.dumps(dict(status="READY_FOR_SEPARATE_HANDOFF_NOT_PREDICTING",raw_receipt_sha256=h(nb),token_sha256=h(b),
                       public_evidence_sha256=h(evidence),private_lane_builder_sha256=h(s.encode("utf8")))))
if __name__=="__main__":main()
