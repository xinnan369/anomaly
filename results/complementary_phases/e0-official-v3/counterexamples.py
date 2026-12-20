"""Run from either pinned checkout, with a temporary volume outside the repo."""
import json
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch
import numpy as np

sys.path.insert(0, str(Path.cwd()))
from tools.attribution import phase_revision as rev, phase_audit as audit
from tools.attribution import phase_run as run, phase_stats as ps, phase_math as pm

head = rev.git('rev-parse','HEAD').decode().strip()
old = head == 'b494ca3730c9c03cd1f17771f4f9d67391411704'
rev.need(old or head == '6b704cff22da003b58e1acd49a4b80a5e19cdf50','wrong checkout')
result = dict(head=head, release_authorized=False)
with tempfile.TemporaryDirectory(prefix='virtual-matrix-') as temp:
    folder = Path(temp)
    src = Path('results/complementary_phases/e0-revision')
    m, v, r = [json.loads((src/(k+'.json')).read_bytes()) for k in ('metrics','validation','receipt')]
    rev.need(len(m['cases'])==8 and all(c['revision']['status']=='UNAVAILABLE' for c in m['cases'])
             and v['command_exit']==[0,0,0,1], 'wrong fixture')
    m['status']=r['status']=r['metric_library_status']='E0_SYNTHETIC_PASS'
    v['metrics_exit']=r['audit_exit']=0
    for name,obj in [('metrics.json',m),('validation.json',v)]:
        run.write(folder/name,obj)
        r['outputs'][name]=rev.lf((folder/name).read_bytes())
    run.write(folder/'receipt.json',r)
    if old:
        with patch.object(rev,'REV',str(folder)):
            result['false_pass']=rev.audit()['current']
        rev.need(result['false_pass']==m['status'],'legacy verdict')
    else:
        from tools.attribution import phase_evidence as ev
        try:
            ev.validate(m,v)
        except ValueError as exc:
            result['false_pass']=str(exc)
        rev.need('matrix verdict' in result.get('false_pass',''),'expected rejection')

with tempfile.TemporaryDirectory(prefix='virtual-audit-') as temp:
    q=Path(temp)
    run.write(q/"virtual-config.json",dict(head="fixture",bindings={}))
    def seal(stage,verdict,**files):
        files["exit.json"]=dict(verdict=verdict,stage=stage,exit=0)
        outputs={}
        for k,v in files.items():
            p=q/(stage+"-"+k)
            run.write(p,v)
            outputs[p.name]=audit.sha(p)
        doc=dict(stage=stage,verdict=verdict,virtual=True,head="fixture",
                 anchor="fixture",config={},outputs=outputs)
        run.write(q/(stage+"-seal.json"),doc)
        return doc
    x=np.zeros((1,10,4,1,1))
    designs={c:{str(j):{k:pm.design(x,i,j,k) for k in 'CHV'} for j in range(12)}
             for i,c in enumerate(audit.CLASSES)}
    seal('fit','PASS',**{'design.json':designs})
    seal('calibration','PASS')
    rows=[[dict(c_pixels=4,p_pixels=2,total_pixels=602112,c_domains=2,p_domains=1,
                category=c,identity=c,ec=1,er=2,eh=2,ev=2,mc=1,mb=3)] for c in audit.CLASSES]
    weights=[[[1],[1]] for c in rows]
    sm=ps.audit_small_tables(rows,weights)
    stop='STOP_DEV_FRAGMENTATION'
    rev.need(sm['development']==stop,'expected fragmentation')
    for count,claim in [(10,'PASS'),(20,stop)]:
        small=dict(rows=rows,labels=None,weights=weights,summary=sm)
        risk=dict(domains_c=count,domains_p=10,pixel=sm["pixel"]["ordinary"],object=sm["object"]["ordinary"])
        doc=seal('development',claim,**{'small-tables.json':small,'risk.json':risk})
        for key,values in (
            ("objects",[dict(category=c,method=k,identity=c,K=n*2,domains=n)
                        for c in audit.CLASSES for k,n in (("C20",2),("P",1))]),
            ("errors",[dict(category=c,index=0,view=j,E_C=1,E_R=2,E_H=2,E_V=2,M_C=1,M_B=3)
                       for c in audit.CLASSES for j in range(12)])):
            p=q/("development-"+key+".csv")
            run.table(p,values)
            doc["outputs"][p.name]=audit.sha(p)
        run.write(q/"development-seal.json",doc)
        try:
            verdict=audit.audit(q)['seals']['development']
        except ValueError as exc:
            verdict=str(exc)
        try:
            run.gate('test',q,True)
            gate='accepted'
        except run.Block as exc:
            gate=str(exc)
        rev.need(not (q/'test').exists(),'unexpected test directory')
        result[str(count)+'/10']=dict(audit=verdict,virtual_predecessor=gate)
        if count==20:
            rev.need(verdict==stop and 'predecessor' in gate,'STOP control')
        elif old:
            rev.need(verdict=='PASS' and gate=='accepted','legacy conflict')
        else:
            rev.need(all('domains_c' in s for s in (verdict,gate)),'missing rejection')
print(json.dumps(result,sort_keys=True))
