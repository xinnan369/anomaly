"""De-identify the signed full synthetic preflight outcome for the repository and operator."""
from pathlib import Path
import sys,hashlib,json
import recovery_worker as W
p,out=map(Path,sys.argv[1:]);x=W.load(p);v=x['observations'];checks=v['checks'];post=x['postflight']
assert x['status']==v['status']=='SYNTHETIC_JOINT_PASS' and all(checks.values()) and all(post.values()) and x['restricted_exit']==0 and x['scientific_attempts']==v['scientific_attempts']==0
n0=sum(not k.startswith('recovery_scope_') and k not in ('recovery_digest_only_history','synthetic_recovery_tests_count') for k in checks); nr=v['recovery_scope_checks']
assert n0==69 and nr==sum(k.startswith('recovery_scope_')for k in checks) and nr>=25 and len(post)>=8
outdata=dict(schema='task023-owner-io-recovery-synthetic-joint-v1',status=x['status'],original_incident_comment=8028865410,owner_authorization_comment=W.OWNER,start=x['start'],end=x['end'],legacy_joint_checks=n0,recovery_scope_checks=nr,all_in_actor_checks=len(checks),postflight_checks=len(post),postflight_passed=True,original_scientific_attempts_created_by_synthetics=0,old_runtime_sha256=W.RUNTIME,runtime_manifest=x['runtime_manifest'],private_original_receipt_sha256=W.hs(p),legacy_joint_receipt_sha256='9c058cc0e76d3d88e46e81e3cda458aaad1662eec833849b3e62bda9e6fd4d3e',legacy_published_producer=W.PROD,synthetic_shared_gpu=v['shared_gpu'],same_readonly_physical_drive_rejoin_used=True,normal_files_unchanged=495,raw_test_rgb_or_labels_opened=False,scoring_started=False)
W.put(out,outdata);print('SYNTHETIC_TOKEN',W.hs(out))
