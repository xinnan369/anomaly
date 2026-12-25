"""Independent supervisor for the read-only TASK023 two-source frozen prediction verifier.
No score, labels, old identities, model, original RGB, or task keys are opened. A run directory is single-use.
Paths supplied as CLI to make the public source host-independent. Role command uses copied minimal tools only."""
from pathlib import Path
import argparse, datetime, hashlib, json, os, shutil, subprocess, sys, time, re
PINS={"Bird":["historical_read_only","2f4a8a7e41cdc1a3236c096af9c8fafc1b84195ee923cf6972ab87d37ed8e225","0260cafaeb72c100c86fad607e0bf4201fa7b3783ac9f0f9001cf09a7cded1c6","99c964e388493b4685ff5d3920baf3fa41ef7e5f779ba27f623ca589e3dbf39d"],"Car":["historical_read_only","5f7791cf6ea443274e42db02889628d1862aee0b89d7229275606edd9ecf7b1d","5342a4f666993ea5d63c74174d36ed51346ccbb9ad9f89b6394f30c6aa6ea23f","3cf58c569099e4288941750bf23e606dc55dc9bebec23784c78d13ab951d99e5"],"Cube":["historical_read_only","c872ac32a8dbc256154a20842be33e59feb6a21b23841259450edd84f5ea4a44","a0b2f67959527c6c0463454ebfbe07361b8b486b7a28aa878d3a874bcdbf1304","5021db392e3222bc49e10be6c174e14488e2ad5da76cdf6dbcceaf16bcd64995"],"Dice":["historical_read_only","c1504a7296aacb977bd75c01135595c9a30b470761b9dce3d565b05c9d0f03cc","93f9e3fccc253767f92f36a0b548c5f49edf7dd56c91eff50039590660459d1f","f10723595c8b569d39dc30a020669ffa8903ac92af759d68e70f04ad80ffa272"],"Doll":["historical_read_only","a9a1b138fa3db5aa21ec6617320ccfb263e2ddf55b9e05be619826b627ecd824","9e121e0684dc53fffb9605b8771f9488521d8d34cb590ede962d7411f53739d6","913c9883e86febc815d1181d4cf0f6d0c95f236d72faaee97687d5dcb33f1e25"],"Holder":["recovery_event_1","1951582fce0f8a235418f8df21cbd9a2308fb66867ae8c221bf6c2eb089f781e","645ba67dc3a9c820096761a22e612e88d671a31e2204439bd86875024a4bcb72","7e494124667c8e58ecb3a2cb66d9d5aaf50fb6e76a2d630af89a9c33ffcfe921"],"Motor":["recovery_event_1","f909b180d09fd547f3482cf62e6817ef55b9a136571e7da303910458a3cbe809","c0aba9d0c8da7c4b51b4028fa31c149a3201477e5193c7e6276e7c10529a8f51","68523f521d7a18b946b1d2eb28f9f5afa7ba69aa84cec373eb2469fab5bf4da2"],"Ring":["recovery_event_1","a2de1812632e9c9220a6be854c4c85134535d3b241cf06e9e83b20c7a722513a","de7efd3c95b56db1321d344f04188c3e3218f164772fecf5a23fa9366ce43ad0","93844820bf74d01394fbb9b45164176c651e1ead9b1fe7a30f2e7a7a9f3a49d7"],"Teapot":["recovery_event_1","ad0436fa8cada1c62030c4b608f14c1947a5296e6e46acbc833ab0c2509748ba","06909f680f4785ad2a0d14366a1e6b1d93c03425e95ab308b7d217c52c0e2218","17cbc3352b2bffadf56fc0aa293009196d3a947cefd197510a135432c8afa051"],"Tube":["recovery_event_1","59dc744547d5e05182f49b0e219c560336538e3f763f949e51778ac23d1c5b54","78d022b865b1f29ac1bf6b92f45a2663f6904bdef4457d77f91606fae8eb9651","643ee5684b97fa67b852f97bd5748986aadad4a166e10bf303c92ffd0cf6100c"]}
HASHES={'projection-receipt':'65c22d87aa0cf1607fdf2f61080cb3212a84d358e61a63312bbcb72fcef98ece','projection':'b0168b8ab9d0aad3f94ddb95e72348813be3b4385c42a4556732e1ed3efa0f4c','audit':'113edcb6381ce04bd549122426198290dc81bcb57f3d719acf266938e9e5cb6c','index':'2a5d5777d487b8e045c3ab55cfed50a2aa4358709173829ae53ad0c0e8b778d1','freeze':'7b721be6f516985ad17125b9bac970b5ef8be6bcee125533749aae7399df50ee','runtime':'7003323a299a9c4914aee4fba445e64581decda9d3d6597f44b686ff4325e485','actor':'33c9470a42a8e3950dca1442e5b5fb5d8583ee27247b6a3fa5f46399f5f46526','builder':'b36026562f07146780c94d73d4b7459050fe84b04f8be57e53687213ec957577','recovery':'03927eff6d064b48a5f344a72d2b1d6ca74f853a9ddda3c45b59751c4a99dc14','suffix':'9e6a124cbc7a134c8990486f6a683d91896de322d2b313862fca90f8f76b2310'}
def ck(q,m):
    if not q:raise ValueError(m)
def h(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def get(p,sha):
    ck(p.is_absolute() and p.is_file() and not p.is_symlink() and p.resolve(strict=True)==p and h(p)==sha,'prior receipt identity mismatch')
    return json.loads(p.read_bytes())
def write(p,x):
    with p.open('x',encoding='utf-8') as f:json.dump(x,f,sort_keys=True,indent=2);f.write('\n')
def execute(argv):
    cp=subprocess.run(list(map(str,argv)),stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.PIPE,close_fds=True)
    # In case a frozen dependency stops, preserve full raw output only in private verifier state, not in repository.
    if cp.returncode:
        with (a.out/('verifier-failure-'+str(int(time.time()))+'.txt')).open('xb') as fh:fh.write(cp.stdout+b'\n'+cp.stderr)
        raise ValueError('role child exited '+str(cp.returncode))
    return cp.stdout
def main():
    control=a.base/'score-shadow-control-v1';comp=a.base/'labelprep-compat-v1'
    for key,fn in [('runtime','score_role_runtime_v1.py'),('actor','score_real_actor_v1.py'),('builder','build_verify_config.py')]:
        ck(h(comp/fn)==HASHES[key],'executable pin '+key)
    p=get(control/'private-projection.json',HASHES['projection']); receipt=get(control/'projection-receipt.json',HASHES['projection-receipt'])
    ck(p['audit_sha256']==receipt['prediction_audit_sha256']==HASHES['audit'] and p['freeze_sha256']==receipt['normal_freeze_sha256']==HASHES['freeze'] and p['index_sha256']==receipt['index_sha256']==HASHES['index'],'ledger cross-binding mismatch')
    old,new,stage,logical=map(Path,(p['old'],p['recovered'],p['stage'],p['logical_state']))
    ck(old==logical/'prediction' and old!=new and logical!=stage,'two-source mixing')
    ix=get(stage/'prediction/prediction-index.json',HASHES['index']);fr=get(stage/'freeze.json',HASHES['freeze'])
    v=ix['io_recovery_provenance']
    ck(v['independent_audit_sha256']==HASHES['audit'] and v['score_projection_only'] is True and v['original_attempts']==v['recovery_events']==1 and v['old_class_recomputations']==0 and v['suffix_index_sha256']==HASHES['suffix'] and v['recovery_event_sha256']==HASHES['recovery'] and v['original_attempt_sha256']==p['old_attempt_sha256'] and v['original_failure_sha256']==p['old_failure_sha256'],'single recovery provenance')
    ck(h(old/'attempt.json')==p['old_attempt_sha256'] and h(old/'failure.json')==p['old_failure_sha256'] and h(new/'recovery-event.json')==HASHES['recovery'] and h(new/'suffix-index.json')==HASHES['suffix'],'old/suffix receipt preservation')
    ck(set(q.name for q in (old/'Holder').iterdir())=={m+'.npy' for m in ('A','B','P','R20','B40','C20')},'old Holder partials not retained or selected')
    for st in (logical,stage,new.parent):
        for n in ('labels-pack','score'):ck(not(st/n).exists(),'formal outputs already exist')
    ck(not(old/'prediction-index.json').exists(),'old canonical index unexpectedly populated')
    for _,rec in fr['receipts'].items(): ck(h(stage/rec['path'])==h(logical/rec['path'])==rec['sha256'],'normal component receipts')
    ck(set(p['classes'])==set(ix['classes'])==set(PINS),'classes missing')
    counts=0; distinct=set(); methods={'A','B','P','R20','C20','B40'}
    for num,(cl,pins) in enumerate(PINS.items()):
        kind,seal_sha,runtime_sha,diagnostic_sha=pins
        origin=old if num<5 else new
        ck(kind==v['origins'][cl] and Path(p['classes'][cl])==origin/cl and (origin/cl).resolve(strict=True)==origin/cl,'physical source class mismatch')
        sub=ix['classes'][cl]; ids=sub['ids'];ck(len(ids)==(69 if cl=='Holder' else 70) and all(type(x)is str and re.fullmatch('[0-9a-f]{64}',x) for x in ids) and set(ids).isdisjoint(distinct) and len(set(ids))==len(ids),'opaque order contract');distinct.update(ids)
        ck(set(sub['methods'])==methods,'six methods missing')
        for name,seallabel,expected in [('class-seal.json','class_seals',seal_sha),('runtime-seal.json','runtime_class_seals',runtime_sha),('diagnostics.json','diagnostic_seals',diagnostic_sha)]:
            idxrec=ix[seallabel][cl];ck(idxrec=={'path':cl+'/'+name,'sha256':expected},'class pinned/public index mismatch'); data=get(origin/cl/name,expected)
            if name=='class-seal.json':ck(data['ids']==ids and data['methods']==sub['methods'] and data['freeze_sha256']==HASHES['freeze'] and data['diagnostics_sha256']==diagnostic_sha,'complete original row order and prediction methods')
            if name=='runtime-seal.json':ck(data=={'amendment_sha256':ix['runtime_amendment_sha256'],'class_seal_sha256':seal_sha},'runtime and class seals not bound')
            if name=='diagnostics.json':ck(len(data['rows'])==len(ids)*12,'view diagnostics incomplete')
        counts+=len(ids)
    ck(counts==699 and len(distinct)==699,'total distinct anonymous specimens')
    mem_kib=int(next(x.split()[1]for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))
    ck(mem_kib>=512*1024 and shutil.disk_usage(stage).free>=2**30,'insufficient host resources')
    ck(not a.out.exists(),'independent verifier already initialized')
    execute(['/usr/bin/python3','-B',comp/'build_verify_config.py',control,comp,a.source,a.venv,a.pybase,a.out])
    cfg=a.out/'launcher.json';cfgsha=h(cfg);cfgdoc=get(cfg,cfgsha)
    ck(cfgdoc['role']=='verify' and not any(k in cfgdoc for k in ('label_source','key','label_manifest','sharing_manifest','admission')),'verify config includes label authority')
    start=time.monotonic()
    out=execute(['/usr/bin/ionice','-c','3','/usr/bin/nice','-n','15','/usr/bin/unshare','--user','--map-root-user','--mount','--net','--pid','--fork','--kill-child','--propagation','private','/usr/bin/python3','-B',comp/'score_role_runtime_v1.py',cfg,cfgsha])
    measured=json.loads(out.decode().strip().splitlines()[-1])
    ck(measured['status']=='PASS_REAL_DUAL_ORIGIN_FROZEN_PREDICTION_VERIFIER' and measured['classes']==10 and measured['views']==8388 and measured['objects']==699 and measured['arrays']==60 and measured['array_bytes']==10101038592 and measured['scientific_attempts_created']==measured['score_attempts_created']==0 and not measured['source_key_or_label_visible'] and not measured['labels_opened'],'frozen role verification failed')
    for st in (logical,stage,new.parent):
        for n in ('labels-pack','score'):ck(not(st/n).exists(),'unexpected formal output appeared')
    result=dict(schema='task023-independent-real-dual-source-verify-v1',status='PASS_COMPLETE_READONLY_PREDICTIONS_NO_LABELS',actor_result=measured,anchors=HASHES,launcher_sha256=cfgsha,verifier_script_sha256=h(Path(__file__)),verified_original_categories=5,verified_recovered_categories=5,opaque_orders_matched=10,actual_diagnostic_and_runtime_per_class_matched=10,partial_original_holder_files_retained=6,formal_labelprep_attempts=0,formal_scores=0,public_row_values_exported=0,phase='single independent verify not score',cpu_thread_limit=1,linux_nice=15,linux_io_class='idle',host_available_ksize_kib=mem_kib,round_seconds=round(time.monotonic()-start,3))
    write(a.report,result); print(json.dumps({'status':result['status'],'sha256':h(a.report),'round_seconds':result['round_seconds'],'array_bytes':measured['array_bytes']}))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('base','source','venv','pybase','out','report'):p.add_argument('--'+k,required=True,type=Path)
    a=p.parse_args();main()
