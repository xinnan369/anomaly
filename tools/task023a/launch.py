"""TASK-023A trusted coordinator. The three paths are explicit local-role manifests.
Public invocation: python -B launch.py <synthetic|pred-audit|score> <private-config>
<program-dir> <attempt-root> [independent-admission-receipt SHA256]. A single formal
destination is pinned in the private config for each real role; no original task entry.
All adapters and path-dependent config are tested before the score attempt is claimed.
"""
import os,sys,json,hashlib,subprocess,datetime,time,stat
from pathlib import Path
from namespace import build,ANCHOR

def ck(x,msg):
    if not x:raise ValueError(msg)
def h(p):
    z=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):z.update(b)
    return z.hexdigest()
def canon(p):
    p=Path(p);ck(p.is_absolute() and p.resolve(strict=True)==p,'noncanonical authorized path');return p
def js(p):return json.loads(Path(p).read_bytes())
def out(p,obj):
    with Path(p).open('x',encoding='utf-8',newline='\n') as f:
        json.dump(obj,f,sort_keys=True,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def rootcheck(v,p,pg,rt):
    return canon(v['task_root'])==canon(rt) and p==rt/'private.json' and pg==rt/'program'
def fixed_program(prog,manifest):
    keys={'metrics.py','actor.py','launch.py','namespace.py','test_score.py','protocol.json'}
    ck(set(manifest.get('program_sha256',{}))==keys and all(h(canon(prog/n))==v for n,v in manifest['program_sha256'].items()),'exact predata program set/hash')
def main():
    mode=sys.argv[1];assert mode in ('synthetic','pred-audit','score')
    cfgpath=canon(sys.argv[2]);private=js(cfgpath);prog=canon(sys.argv[3]);dest=Path(sys.argv[4])
    ck(dest.parent.resolve(strict=True)==dest.parent and not dest.exists(),'fresh attempt destination')
    cp=js(prog/'protocol.json');pins=cp['hashes'];cl=cp['classes'];me=cp['methods']
    fixedroot=Path.home()/'task023a-score-v1'
    ck(rootcheck(private,cfgpath,prog,fixedroot),'canonical fixed task workspace/config/program')
    mode_dir={'pred-audit':'prediction-audit-once','score':'paired-score-once'}.get(mode)
    if mode_dir:
        fixed=canon(private['task_root'])/mode_dir
        ck(dest==fixed and cfgpath.parent==canon(private['task_root']),'global role attempt location')
    staged={'metrics.py':'metrics.py','actor.py':'actor.py','protocol.json':'protocol.json','test_score.py':'test_score.py'}
    release=canon(private['source_code_only']);mfile=canon(private['runtime_manifest']);m=js(mfile)
    ck(h(mfile)==pins['code_only_manifest'] and {p.relative_to(release).as_posix() for p in release.rglob('*') if p.is_file()}==set(m),'allowlisted whole code-only source tree')
    ck(all(h(release/k)==v for k,v in m.items()),'code-only release hash')
    py=private['python'];pb=canon(private['python_base']);ext=canon(private['psutil']);helpers=private['helpers']
    ck(h(helpers['proc_alias'])=='6717337d65c969a3e6bbd5aab597f0ff3f8206ee76257c606860ec3aa9707214' and h(helpers['thread_comm'])=='a238f70e3159ab3ae30d5671c6e1aaf720a631e0a265e89a7b9ff27d7450e201','frozen helper')
    starter=canon(private['trusted_starter']);ck(h(starter)=='d748bb1f43b35b073be0814f18abcd60bc0bff758050befd5aa15a7922b3dd2b','frozen bootstrap')
    nss=build(canon(private['namespace_template']))
    pg=[[str(canon(prog/a)),'/program/'+b] for a,b in staged.items()]
    allowed=[];contract={'mode':mode};gate_sha=None
    if mode!='synthetic':
        proj=canon(private['projection']);ck(h(proj)==pins['projection'],'original projection map')
        pr=js(proj);stage=canon(pr['stage']);idx=canon(stage/'prediction'/'prediction-index.json')
        ck(h(idx)==pins['index'] and h(stage/'freeze.json')==pins['freeze'],'index and freeze anchor')
        normal=['freeze.json','probe/receipt.json','fit/receipt.json','calibration/receipt.json','development/receipt.json']
        ck(set(pr['normal_files'])==set(normal) and set(pr['classes'])==set(cl),'projection roles')
        for rel in normal:allowed.append([str(canon(stage/rel)),'/normal/'+rel])
        allowed.append([str(idx),'/pred/prediction-index.json'])
        for c in cl:
            d=canon(pr['classes'][c]);expected={x+'.npy' for x in me}|{'runtime-seal.json','class-seal.json','diagnostics.json'}
            ck({k.name for k in d.iterdir()}==expected,'only sealed prediction files allowed')
            for name in sorted(expected):allowed.append([str(canon(d/name)),'/pred/'+c+'/'+name])
    if mode=='score':
        ck(len(sys.argv)==9,'independent admission and separate root instruction binding required')
        gate=canon(sys.argv[5]);gate_sha=sys.argv[6];ck(gate==Path.home()/'task023a-independent-review-v1'/'score-admission.json' and h(gate)==gate_sha,'fixed independent admission exact hash')
        g=js(gate);ck(g['issue']==74 and g['status']=='PASS' and g['schema']=='task023a-score-admission-v1' and g['available'] in (['H','N'],['H'],['N']) and g['independent_admission'] is True and g['private_config_sha256']==h(cfgpath),'no real score admission')
        pub=canon(prog/'release-manifest.json');ck(h(pub)==g['predata_manifest_sha256'],'predata manifest changed')
        manifest=js(pub);fixed_program(prog,manifest)
        go=canon(sys.argv[7]);ck(go==fixedroot/'root-go.json' and h(go)==sys.argv[8],'root decision binding')
        gr=js(go);ck(gr['schema']=='task023a-root-go-v1' and gr['issue']==74 and gr['role']=='paired-score-once' and gr['admission_sha256']==gate_sha and gr['private_config_sha256']==h(cfgpath) and gr['root_explicit_go'] is True,'no root permission for this exact independently admitted attempt')
        pred=canon(Path(private['task_root'])/'prediction-audit-once/out/prediction-audit.json');ck(h(pred)==g['prediction_audit_sha256'],'prediction-only re-audit binding')
        lp=canon(private['label_pack']);labels=canon(lp/'labels.json')
        ck(h(labels)==g['labels_sha256'],'independently bound sanitized manifest')
        # Do not derive ANY allowed input from a real ID or a path in a label payload.
        allowed.extend([[str(pred),'/pred-audit.json'],[str(gate),'/admission.json'],[str(labels),'/pack/labels.json']])
        for z in g['available']:
            for c in cl:allowed.append([str(canon(lp/z/(c+'.npy'))),'/pack/'+z+'/'+c+'.npy'])
        contract.update({k:g[k] for k in ['available','labels_sha256','prediction_audit_sha256','predata_manifest_sha256']})
        contract['admission_sha256']=gate_sha
    if mode=='synthetic':
        only=canon(private['fixture_marker']);ck(only.read_bytes()==b'TASK023A','synthetic dummy');allowed=[[str(only),'/fixture/marker']]
    contract['readonly_destinations']=[dst for _,dst in allowed]
    ck(len(set(v[1] for v in allowed))==len(allowed),'ambiguous input projection')
    dest.mkdir(mode=0o700);(dest/'rootfs').mkdir(mode=0o700);(dest/'out').mkdir(mode=0o700)
    out(dest/'claim.json',dict(schema='task023a-isolated-attempt-v1',issue=74,role=mode,attempt=1,started_utc=now(),private_config_sha256=h(cfgpath),namespace_sha256=hashlib.sha256(nss.encode()).hexdigest(),admission_sha256=gate_sha,root_go_sha256=sys.argv[8] if mode=='score' else None,new_model_calls=0))
    (dest/'namespace.py').write_text(nss,encoding='utf-8');out(dest/'contract.json',contract)
    q=dict(kind=mode,source=str(release),python=py,python_base=str(pb),psutil=str(ext),helpers=helpers,program_files=pg,readonly_inputs=allowed)
    out(dest/'launcher.json',q);start=time.monotonic()
    cmd=['unshare','--user','--map-root-user','--mount','--net','--pid','--fork','--kill-child','--propagation','private','/usr/bin/python3','-B',str(starter),str(dest/'launcher.json')]
    rc=-1;exc=None
    try:
        with (dest/'stdout.log').open('xb',buffering=0) as a,(dest/'stderr.log').open('xb',buffering=0) as b:
            r=subprocess.run(cmd,cwd='/',stdin=subprocess.DEVNULL,stdout=a,stderr=b,close_fds=True,timeout=86400);rc=r.returncode
    except BaseException as e:exc=type(e).__name__
    out(dest/'terminal.json',dict(schema='task023a-isolated-terminal-v1',issue=74,role=mode,claim_sha256=h(dest/'claim.json'),rc=rc,exception=exc,
          seconds=time.monotonic()-start,end_utc=now(),stdout_sha256=h(dest/'stdout.log'),stderr_sha256=h(dest/'stderr.log'),status='PASS' if rc==0 else 'FAILED_RETAIN_NO_RETRY'))
    return rc if rc>=0 else 1
if __name__=='__main__':sys.exit(main())
