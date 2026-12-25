"""Independent frozen regression of 65 distinct tests using only source, public archives and mock inputs."""
from pathlib import Path
import argparse, hashlib, json, os, subprocess, sys, unittest, warnings
def h(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def flat(s):
    for t in s:
        if isinstance(t,unittest.TestSuite):yield from flat(t)
        else:yield t
if sys.argv[1]=='child':
    root=Path(sys.argv[2]); subset=sys.argv[3]; os.chdir(root);sys.path.insert(0,str(root))
    suite=unittest.defaultTestLoader.discover(str(root/'tests/task023'),pattern='test_history.py' if subset=='history' else 'test_*.py')
    selected=[t for t in flat(suite) if (subset=='history')==(t.id().split('.')[0]=='test_history')]
    ids=sorted(t.id() for t in selected)
    result=unittest.TestResult();unittest.TestSuite(selected).run(result)
    print(json.dumps({'status':'PASS' if result.wasSuccessful() and not result.skipped else 'FAIL','n':result.testsRun,'ids':ids,'skips':len(result.skipped),'errors':[(t.id(),trace.splitlines()[-1])for t,trace in result.errors],'failures':[(t.id(),trace.splitlines()[-1])for t,trace in result.failures]}))
    raise SystemExit(0 if result.wasSuccessful() and not result.skipped else 1)
def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--history',type=Path,required=True);p.add_argument('--report',type=Path,required=True);a=p.parse_args()
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1',GIT_NO_LAZY_FETCH='1',GIT_ALLOW_PROTOCOL='file',GIT_TERMINAL_PROMPT='0')
    r= a.history/'public-history-input-receipt.json';d=json.loads(r.read_bytes());assert h(r)=='748621f008e5da14a46d3a8a6a5ff882251281a023221ac5e68eb2a74d7226a9'
    assert d['outputs_verified']==19 and d['parent_sources_verified']==68 and d['bytes']==6945193 and d['no_private_data']
    for fname,key in [('tests/task023/test_history.py','test_code_sha256'),('tools/task023/audit_history.py','source_code_sha256')]:
        lhs=(a.source/fname).read_bytes(); rhs=(a.history/fname).read_bytes();assert lhs==rhs and hashlib.sha256(lhs).hexdigest()==d[key]
    m=json.loads((a.history/'results/backbones_baselines/archive/manifest.json').read_bytes());assert h(a.history/'results/backbones_baselines/archive/manifest.json')==d['manifest_sha256']
    sources=m['source_sha256'];archive=m['output_sha256'];assert len(sources)==68 and len(archive)==19
    total=0
    git=lambda *cmd: subprocess.check_output(['git','-C',str(a.history),*cmd],env=env,stderr=subprocess.DEVNULL)
    for name,want in sources.items():
        b=git('show',d['parent']+':'+name);assert hashlib.sha256(b).hexdigest()==want;total+=len(b)
    for name,want in archive.items():
        rel='results/backbones_baselines/archive/'+name;b=(a.history/rel).read_bytes();assert b==git('show',d['archive_ref']+':'+rel) and hashlib.sha256(b).hexdigest()==want;total+=len(b)
    assert total==d['bytes']
    chunks={}
    for name,tree in [('nonhistory',a.source),('history',a.history)]:
        cp=subprocess.run([sys.executable,'-B',__file__,'child',str(tree),name],env=dict(env,PYTHONPATH=str(tree)),cwd=tree,stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.PIPE,close_fds=True)
        row=json.loads(cp.stdout.decode().strip().splitlines()[-1]);chunks[name]=row
        if cp.returncode or row['status']!='PASS':
            print('INDEPENDENT REGRESSION FAILED',name,row['errors'],row['failures'],row['skips']);sys.exit(1)
    allids=chunks['nonhistory']['ids']+chunks['history']['ids']; assert len(set(allids))==len(allids)==65 and (chunks['nonhistory']['n'],chunks['history']['n'])==(61,4)
    o={'schema':'task023-independent-frozen-regression-split-v1','status':'PASS_ALL_65_DISTINCT_FROZEN_TESTS','test_count':65,'scope':'public archives and synthetic fixtures only','nonhistory_pass':61,'history_pass':4,'skipped':0,'failed':0,'errors':0,'test_id_set_sha256':hashlib.sha256(('\n'.join(sorted(allids))+'\n').encode()).hexdigest(),'direct_old_sources_verified':68,'current_archive_files_verified':19,'total_public_bytes_verified':total,'original_input_receipt_sha256':h(r),'executor_sha256':h(Path(__file__)),'two_shadows_source_and_history_only':True,'network_allowed':False,'real_scientific_attempts':0,'original_tests_modified':False,'test_cases':sorted(allids)}
    with a.report.open('x',encoding='utf-8')as f:json.dump(o,f,indent=2,sort_keys=True);f.write('\n')
    print(o['status'],o['test_count'],h(a.report))
if __name__=='__main__':main()
