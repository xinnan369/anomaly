"""Build a new verification-only config from the actual audited projection.
No source labels, masks or keys permitted. Config is private and shell launch requires its exact SHA."""
from pathlib import Path
import sys,json,hashlib
def h(p):
 d=hashlib.sha256()
 with Path(p).open('rb')as f:
  for b in iter(lambda:f.read(4<<20),b''):d.update(b)
 return d.hexdigest()
def load(p):return json.loads(Path(p).read_bytes())
def put(p,o):
 with p.open('x',encoding='utf-8',newline='\n')as f:json.dump(o,f,sort_keys=True,indent=2);f.write('\n')
def main():
 control,compat,source,venv,pybase,out=map(Path,sys.argv[1:]);out.mkdir(exist_ok=False)
 proj=control/'private-projection.json';rec=control/'projection-receipt.json';d=load(proj)
 assert h(rec)=='65c22d87aa0cf1607fdf2f61080cb3212a84d358e61a63312bbcb72fcef98ece' and load(rec)['projection_sha256']==h(proj)
 assert d['audit_sha256']=='113edcb6381ce04bd549122426198290dc81bcb57f3d719acf266938e9e5cb6c'
 assert not (Path(d['stage'])/'labels-pack').exists() and not (Path(d['stage'])/'score').exists()
 assert h(compat/'score_role_runtime_v1.py')=='7003323a299a9c4914aee4fba445e64581decda9d3d6597f44b686ff4325e485'
 assert h(compat/'score_real_actor_v1.py')=='33c9470a42a8e3950dca1442e5b5fb5d8583ee27247b6a3fa5f46399f5f46526'
 q=dict(scope='OWNER_REVIEW_SCORE_ROLE_V1',role='verify',index_sha256=d['index_sha256'],logical_state=d['logical_state'],freeze_sha256=d['freeze_sha256'],audit_sha256=d['audit_sha256'])
 c=out/'actor-contract.json';put(c,q);root=out/'rootfs';root.mkdir()
 cfg=dict(scope=q['scope'],role='verify',owner_review=6504378725,projection_config=str(proj),projection_sha256=h(proj),stage=d['stage'],logical_state=d['logical_state'],classes=d['classes'],normal_rel=d['normal_files'],rootfs=str(root),actor=str(compat/'score_real_actor_v1.py'),actor_sha256=h(compat/'score_real_actor_v1.py'),actor_contract=str(c),actor_contract_sha256=h(c),compat_worker=str(compat/'labelprep_shared_native_v1.py'),compat_contract=str(compat/'native_shared_contract.py'),source=str(source),python=str(venv/'bin/python'),venv=str(venv),pybase=str(pybase))
 cf=out/'launcher.json';put(cf,cfg);print('VERIFY_ONLY_CONFIG',h(cf))
if __name__=='__main__':main()
