"""Pure synthetic exporter and Mandarin report rendering regression. No task inputs."""
import sys, subprocess, json, tempfile, csv
from pathlib import Path
import importlib.util
def module(n,p):
    s=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def run():
    root=Path(__file__).resolve().parents[1]; mp=module('metrics',root/'tools/task023a/metrics.py')
    import numpy as np
    C=[f'fixture{i:02}' for i in range(10)];M=mp.METHODS
    D={'H':{c:{m:np.linspace(.1,.2,11)+.001*i+.005*j for j,m in enumerate(M)} for i,c in enumerate(C)},
       'N':{c:{m:np.linspace(.1,.2,11)+.002*i+.002*j for j,m in enumerate(M)} for i,c in enumerate(C)}}
    count=0
    with tempfile.TemporaryDirectory() as td:
        t=Path(td)
        for config,avail in [('both',['H','N']),('one',['N'])]:
            s=t/config;s.mkdir();out=s/'export'
            members={k:D[k] for k in avail}
            z=dict(available=avail,attempt=1,new_model_calls=0,original_score_attempts=0,P_A_area={},summary=mp.paired_summary(members),weight_sha256={},draws_sha256={},mask_comparison={},populations={z:{} for z in avail})
            for i,c in enumerate(C):
                z['weight_sha256'][c]='w';z['P_A_area'][c]=dict(matches=2,objects=2,max_abs_pixel_delta=0,status='PASS',A_alarm_pixels=3,P_alarm_pixels=3)
                if len(avail)==2:z['mask_comparison'][c]=dict(intersection=1,union=3,H_only=0,N_only=2,symmetric_difference=2,different_views=1,empty_H_nonempty_N=1,empty_N_nonempty_H=0,tiny_delta_N_minus_H=2)
                for mask in avail:
                    z['populations'][mask][c]=dict(positive=1,regions=1,tiny=1,empty_views=1)
                    for m in M:
                        name=f'{c}-{mask}-{m}'
                        z['draws_sha256'][name+'.npy']='d'
                        miss=(i==0 and m=='A')
                        rec=dict(category=c,method=m,scope=mask,AP=float(D[mask][c][m][0]),cut=.5,
                             risk={k:.05 for k in ('fixed_recall','normal_bg_fpr','abnormal_bg_fpr','tiny_PRO','tiny_region_recall','PRO','region_recall')},
                             near=[dict(target=v,radius=r,actual_recall=v,near_fpr=.01) for v in (.5,.75,.9) for r in (7,14)],
                             AUPRO30=dict(value=None if miss else .05,status='UNDEFINED_OFFICIAL_NAN' if miss else 'VERIFIED'),
                             AUPRO05=dict(value=.02,status='VERIFIED_HISTOGRAM_INTEGRAL'),weight_sha256='w',draw_sha256='d')
                        (s/('point-'+name+'.json')).write_text(json.dumps(rec))
            (s/'results.json').write_text(json.dumps(z));(s/'hist.json').write_text(json.dumps(dict(macro_proportion={m:{'AP':.2} for m in M})))
            subprocess.run([sys.executable,'-B',str(root/'tools/task023a/public_tables.py'),str(s),str(s/'hist.json'),str(out)],check=True)
            subprocess.run([sys.executable,'-B',str(root/'tools/task023a/report_md.py'),str(out),str(s/'report.md')],check=True)
            def rows(p):return list(csv.DictReader((out/p).open()))
            a=rows('class-method-points.csv');assert len(a)==60*len(avail);count+=1
            assert len(rows('near-fpr.csv'))==360*len(avail);count+=1
            assert len(rows('near-fpr-macro.csv'))==36*len(avail);count+=1
            assert len(rows('contrasts-and-did.csv'))==(12 if len(avail)==2 else 5);count+=1
            assert len(rows('class-deltas-leave-one.csv'))==(120 if len(avail)==2 else 50);count+=1
            assert rows('macro-methods.csv')[0]['AUPRO30']=='';count+=1
            assert rows('macro-methods.csv')[0]['AUPRO30_defined_classes']=='9';count+=1
            assert len(rows('area-identity.csv'))==10;count+=1
            assert len(rows('failures-and-missing.csv'))==4;count+=1
            if len(avail)==1:assert rows('mask-overlap.csv')==[dict(status='NA_SINGLE_SCOPE')]
            else:assert len(rows('mask-overlap.csv'))==10
            count+=1
            for fig in ['primary-intervals.svg','did-intervals.svg']:
                from xml.etree import ElementTree as E
                assert E.parse(out/fig).getroot().tag.endswith('svg');count+=1
            msg=(s/'report.md').read_text(encoding='utf-8')
            assert '端点相减' in msg and 'PARTIAL / BLOCKED_MASK_SEMANTICS_MISMATCH' in msg;count+=1
            assert ('只有一套口径' in msg)==(len(avail)==1);count+=1
    print(json.dumps(dict(status='PASS',scenarios=2,assertions=count,actual_data=False)))
if __name__=='__main__':run()
