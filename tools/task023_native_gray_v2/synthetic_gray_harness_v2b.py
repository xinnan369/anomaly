"""Independent outside fixture for all three synthetic score roles.
No real datasets, masks, original IDs, key, bank, predictions or model weights."""
from pathlib import Path
import json,subprocess,sys,shutil,hashlib,os
import score_shadow as P
import score_projection_toy as T
base=Path(sys.argv[1]);release=Path(sys.argv[2]);source=Path(sys.argv[3]);venv,pybase=sys.argv[4:6];base.mkdir(exist_ok=False)
for n in ('gray_role_runtime_v2b.py','synthetic_gray_actor_v2.py','native_role_binding_v2.py'):
 shutil.copyfile(release/n,base/n)
old,new,a=T.mk(base);ix,mounts=P.assemble(old,new,a,synthetic=True)
stage=base/'physical-stage';stage.mkdir();pred=stage/'prediction';pred.mkdir()
for c in P.CL:(pred/c).mkdir()
P.put(pred/'prediction-index.json',ix)
rels=['freeze.json','fit/receipt.json','probe/receipt.json','calibration/receipt.json','development/receipt.json']
for r in rels:
 p=stage/r;p.parent.mkdir(exist_ok=True);p.write_bytes(('synthetic frozen '+r).encode())
private=base/'outside-only';private.mkdir()
for name,bs in [('rgb.mock',b'never real RGB'),('identities.mock',b'never real identities'),('score-neighbor.mock',b'outside scoring'),('unrelated-mask.mock',b'not chosen fake mask')]:
 (private/name).write_bytes(bs)
label=base/'authorized-mock-source';label.mkdir();(label/'authorized.mock').write_bytes(b'independent synthetic authority')
key=base/'mock-key';key.write_bytes(b'not-a-real-key')
lm=base/'mock-label-manifest.json';lm.write_bytes(b'mock independently pinned label manifest')
sm=base/'mock-sharing-manifest.json';sm.write_bytes(b'mock independently pinned sharing sidecar')
outside={p.relative_to(base).as_posix():P.h(p)for d in (old,new,private,label)for p in d.rglob('*')if p.is_file()}
outside['mock-key']=P.h(key);outside[lm.name]=P.h(lm);outside[sm.name]=P.h(sm);outside.update({(stage/r).relative_to(base).as_posix():P.h(stage/r)for r in rels});outside[(pred/'prediction-index.json').relative_to(base).as_posix()]=P.h(pred/'prediction-index.json')
role_tests={}
for i,role in enumerate(('verify','labelprep','score')):
 root=base/(role+'-rootfs');root.mkdir()
 c=base/'actor-contract.json';q=dict(role=role,logical_state='/synthetic-experiment/task023-s-reg4-seen-v1',normal_rel=rels,mock_class_seal_sha256={k:v['class_seal_sha256']for k,v in a['class_seals'].items()},forbidden={p.name:str(p)for p in private.iterdir()}|{'custodian_raw_source_host_path':str(label/'authorized.mock'),'custodian_raw_key_host_path':str(key),'custodian_manifest_host_path':str(lm),'custodian_sharing_host_path':str(sm),'old_failure_host_path':str(old/'failure.json'),'old_partial_host_path':str(old/'Holder'/'partial-only')})
 # Fixture-only metadata updated between completely separate namespaces, not production evidence.
 c.write_text(json.dumps(q),encoding='utf-8')
 conf=dict(scope='SYNTHETIC_ONLY_SCORE_ROLES',role=role,fixture=str(base),stage=str(stage),rootfs=str(root),actor=str(base/'synthetic_gray_actor_v2.py'),actor_contract=str(c),classes=mounts,label_source=str(label),key=str(key),source=str(source),venv=venv,pybase=pybase,python=venv+'/bin/python',logical_state=q['logical_state'],normal_rel=rels)
 conf.update(label_manifest=str(lm),sharing_manifest=str(sm),actor_sha256=P.h(base/'synthetic_gray_actor_v2.py'),compat_worker=str(release/'labelprep_shared_native_gray_v2.py'),compat_contract=str(release/'native_shared_contract.py'))
 cp=base/(role+'-launcher.json');P.put(cp,conf)
 args=['unshare','--user','--map-root-user','--mount','--net','--pid','--fork','--kill-child','--propagation','private','/usr/bin/python3','-B',str(base/'gray_role_runtime_v2b.py'),str(cp),P.h(cp)]
 p=subprocess.run(args,stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.PIPE,close_fds=True,timeout=180)
 (base/(role+'.stdout')).write_bytes(p.stdout);(base/(role+'.stderr')).write_bytes(p.stderr)
 if p.returncode:raise RuntimeError('test-only role '+role+' exit '+str(p.returncode)+': '+p.stderr.decode(errors='replace')[-600:])
 obs=json.loads(p.stdout.decode().strip().splitlines()[-1]);assert obs['status']=='PASS_SYNTHETIC_SCORE_ROLE' and all(obs['checks'].values()) and not obs['real_data_opened'] and obs['real_score_attempts']==0
 assert all(P.h(base/f)==h for f,h in outside.items()),'outside mock bytes changed'
 allowed=set(rels)|{'prediction/prediction-index.json'}
 if role in ('labelprep','score'):allowed.add('labels-pack/labels.json')
 if role=='score':allowed.add('score/receipt.json')
 assert {x.relative_to(stage).as_posix()for x in stage.rglob('*')if x.is_file()}==allowed,'unexpected durable output'
 role_tests[role]=dict(n=len(obs['checks']),checks=sorted(obs['checks']),returncode=p.returncode)
 P.ck(not (old/'prediction-index.json').exists(),'original mock failure modified')
 print(role,'PASSED',len(obs['checks']),flush=True)
P.put(base/'summary.json',dict(schema='task023-score-projection-role-canary-v1',status='PASS_ALL_SYNTHETIC_SCORE_ROLES',role_tests=role_tests,outside_unchanged=len(outside),source_sha256={n:P.h(base/n)for n in ('gray_role_runtime_v2b.py','synthetic_gray_actor_v2.py')},scientific_attempts=0,score_attempts=0,real_labels_rgb_masks_or_keys_opened=False,actual_scoring_authorized=False))
print('ALL_ROLES_PASS',P.h(base/'summary.json'))
