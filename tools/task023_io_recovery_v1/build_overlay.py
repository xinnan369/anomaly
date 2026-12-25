"""Deterministic recovery overlay on the exact accepted, unchanged isolation/runtime sources.
Keeps every original kernel/resource control; changes only role input projection and payload.
"""
from pathlib import Path
import ast,sys,hashlib
H={'wrapper.py':'f7da8f9c3e38db6aa417afa5fed1c219f1dd54e116d58884bb285a4af2fada1e','namespace.py':'7dd0f4de67e7c90d853daeec4792583fd7cb12edb4bcf2e9677a8dff77b5ef7f','probe.py':'a1c414db78a40e33e7d3d6c50a88776a6b9bd36401a497574eb6a5334b50cb4f','intake.py':'9a2f8b81ce56e0194790564fa0f0b1c6b98ce68b097f72449802b4f4b9925435','synthetic_preflight.py':'736377b5872bb27e676c785d5b061f4a48dd62bf8da9555ec2fbc06537d012ab'}
old,local,out=map(Path,sys.argv[1:4]);out.mkdir(mode=0o700,exist_ok=False,parents=False)
def once(s,x,y):
 if s.count(x)!=1:raise ValueError('unexpected predecessor anchor: '+x[:75])
 return s.replace(x,y)
def put(n,data):
 ast.parse(data)
 with (out/n).open('xb')as f:f.write(data.encode())
 (out/n).chmod(0o400)
for n in ('recovery_worker.py','recovery_checks.py','projection.py'):put(n,(local/n).read_text())
for n,hsh in H.items():
 b=(old/n).read_bytes();assert hashlib.sha256(b).hexdigest()==hsh;s=b.decode()
 if n=='wrapper.py':
  s=once(s,"elif q['kind']=='custodian-attested-seen-once':","elif q['kind']=='owner-attested-io-recovery-once':")
  s=once(s,"(['--explicit-frozen-seen-once'],['--verify-accepted-inputs-only'])","(['--execute-owner-recovery'],['--verify-owner-recovery'])")
  s=once(s," with m.boundary(q['state'],expect):"," import projection\n projected=projection.pre(q,cf,expect)\n with m.boundary(q['recovery_state'],projected):")
 elif n=='namespace.py':
  s=once(s,"elif cfg['kind']=='custodian-attested-seen-once' and sys.argv[2:] in (['--explicit-frozen-seen-once'],['--verify-accepted-inputs-only']):","elif cfg['kind']=='owner-attested-io-recovery-once' and sys.argv[2:] in (['--execute-owner-recovery'],['--verify-owner-recovery']):")
  s=once(s,"if sys.argv[2]=='--verify-accepted-inputs-only'","if sys.argv[2]=='--verify-owner-recovery'")
  s=once(s,"bind(cfg['state'],rw=True,noexec=True)","bind(cfg['recovery_state'],cfg['state'],rw=True,noexec=True)\nbind(attempt/'recovery_worker.py','/recovery_worker.py',noexec=True)\nif cfg['kind']=='synthetic-only':bind(attempt/'recovery_checks.py','/recovery_checks.py',noexec=True)")
 elif n=='intake.py':
  ix=s.index(" if action=='--intake-only':return");end=s.index("if __name__=='__main__'",ix)
  s=s[:ix]+""" # Never invoke the original fresh-attempt or --resume entry. New versioned worker verifies immutable incident receipts.
 next_mode='--verify-recovery' if action=='--intake-only' else '--execute-owner-recovery'
 os.execv(sys.executable,[sys.executable,'-B','/recovery_worker.py',next_mode,job,role,proof,source])
"""+s[end:]
 elif n=='probe.py':
  s=once(s,"set(os.listdir(s))=={'freeze.json','probe','fit','calibration','development'}","set(os.listdir(s))=={'freeze.json','probe','fit','calibration','development','history'}")
  needle=" out={'status':'SYNTHETIC_JOINT_PASS'"
  repl=""" import recovery_checks as rc,recovery_worker as rw
 hist=s/'history';hh=cfg['history_hashes']
 ck('recovery_digest_only_history',set(os.listdir(hist))=={'evidence.json','receipt.json','authorization.json'} and all(rw.hs(hist/k)==v for k,v in hh.items()))
 rw.validate_documents(*(rw.load(hist/k) for k in ('authorization.json','receipt.json','evidence.json')))
 findings=rc.exercise()
 for name in findings:ck('recovery_scope_'+name,True)
 ck('synthetic_recovery_tests_count',len(findings)>=25)
 out={'recovery_scope_checks':len(findings),'status':'SYNTHETIC_JOINT_PASS'"""
  s=once(s,needle,repl)
 elif n=='synthetic_preflight.py':
  s=once(s,"for n in ('wrapper.py','namespace.py','probe.py','intake.py'):","for n in ('wrapper.py','namespace.py','probe.py','intake.py','recovery_worker.py','projection.py','recovery_checks.py'):")
  needle="put(H/'joint-input.json',canonical(inp)+b'\\n')"
  repl="""sys.path.insert(0,str(bundle));import recovery_checks as rc,projection
stage=A/'synthetic-recovery-state';docs=rc.documents()
d={k:canonical(v)+b'\\n' for k,v in zip(('authorization.json','receipt.json','evidence.json'), docs)}
projection.prepare(stage,frel,d)
oldout=state/'prediction';oldout.mkdir();prior={'attempt.json':b'synthetic old attempt','failure.json':b'synthetic old failure'}
for c in cl[:5]:
 for m in ['A','B','B40','C20','P','R20']:prior[c+'/'+m+'.npy']=('unique synthetic '+c+m).encode()
 for t in ['class-seal.json','runtime-seal.json','diagnostics.json']:prior[c+'/'+t]=('synthetic '+c+t).encode()
for m in ['A','B','B40','C20','P','R20']:prior['Holder/'+m+'.npy']=('incomplete synthetic '+m).encode()
for k,v in prior.items():
 p=oldout/k;p.parent.mkdir(parents=True,exist_ok=True);put(p,v)
hist_hash={k:h(v) for k,v in d.items()}
inp['history_hashes']=hist_hash
runtime.update({k:h((H/f).read_bytes()) for k,f in [('worker','recovery_worker.py'),('projection','projection.py'),('unit','recovery_checks.py')]})
"""+needle
  s=once(s,needle,repl)
  s=once(s,"put(H/'launcher.json',canonical(cfg)+b'\\n')","cfg.update(recovery_state=str(stage),history_hashes=hist_hash)\nput(H/'launcher.json',canonical(cfg)+b'\\n')")
  s=once(s,"assert not (state/'prediction').exists()","assert oldout.is_dir() and not (stage/'prediction').exists()")
  s=once(s," p=state/'prediction';a=p/'attempt.json'"," p=stage/'prediction';a=p/'attempt.json'")
  s=once(s,"ok=r.returncode==0","post['original_attempt_failure_and_all_prior_prefix_and_partial_bytes_unchanged']=all((oldout/k).read_bytes()==v for k,v in prior.items()) and {p.relative_to(oldout).as_posix() for p in oldout.rglob('*') if p.is_file()}==set(prior)\npost['all_projection_placeholders_unchanged']=all((stage/k).stat().st_size==0 for k in frel)\npost['authenticated_history_unchanged']=all(h((stage/'history'/k).read_bytes())==v for k,v in hist_hash.items())\nok=r.returncode==0")
  s=once(s,"'private_debug_tail':r.stderr[-2100:]","'private_debug_tail':r.stderr[-2100:]")
 put(n,s)
print('BUILT', sorted(H), 'prior sources unchanged')
