#!/usr/bin/env python3
"""Synthetic label custody acceptance; never accepts dataset/state/key arguments.

Requires public pinned TASK-023 producer plus its public test fixture. Uses a
fresh temporary directory and the fixture's fabricated gate, IDs and tiny maps.
No real data, prediction, label preparation, scoring or hardware access.
"""
import argparse, copy, hashlib, importlib.util, json, os, platform, stat, sys, tempfile
from collections import Counter, deque
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
import numpy as np
from PIL import Image, __version__ as pillow_version
import scipy

def need(b,reason):
    if not b: raise ValueError(reason)
def h(b): return hashlib.sha256(b).hexdigest()
def hb(p): return h(p.read_bytes())
def canon(x): return (json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'))+'\n').encode()
def gout(s):
    b=s.read_bytes(); return hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()
def gatefail(fn,needle):
    try: fn()
    except ValueError as err:
        need(needle in str(err),'unexpected synthetic rejection: '+str(err)); return needle
    raise ValueError('expected synthetic rejection: '+needle)
@contextmanager
def case_maker(f):
    c=f.TestLabelPack(); c.setUp()
    try: yield c
    finally: c.doCleanups()
def rp(obj,view,lamp): return 'slots/00/%03d/v%02d/l%02d.png'%(obj,view,lamp)
def native_for(obj,view): return 'native-view-alpha' if (obj,view)==(1,1) else None
def audit(c,native,links,role,verify_bytes=False):
    # Independent converse traversal. Check every coordinate and native asset ID,
    # not just the multiset of hashes or normalized file names.
    expected={}; staged=set(); ids=list(c.ids)
    for pos,i in enumerate(ids):
        for v in range(2):
            for l in range(1,11):
                k=(i,v,l); src=native_for(pos,v)
                expected[k]=src
    need(len(links)==len(expected),'cardinality')
    table={}
    for row in links:
        k=tuple(row['slot']); need(k not in table,'duplicate authority slot')
        table[k]=row
    need(table.keys()==expected.keys(),'slot set')
    for obj,e in enumerate(c.doc['classes']['Bird']):
        need(e['id']==ids[obj] and e['label']==obj,'historical object identity/label')
        for v,lamps in enumerate(e['frames']):
            for l,r in enumerate(lamps,1):
                slot=(ids[obj],v,l); x=table[slot]; token=expected[slot]
                need(x['native']==token,'native identity crosswalk')
                need((r['view_index'],r['lamp'])==(v,l),'slot coordinates')
                if token is None:
                    need(r=={'kind':'NoMask','view_index':v,'lamp':l} and x['dest'] is None,'explicit NoMask')
                    continue
                n=native[token]
                # Separate implementation of the slot naming policy.
                p='/'.join(('slots','00',str(obj).zfill(3),'v'+str(v).zfill(2),'l'+str(l).zfill(2)+'.png'))
                need(r['path']==p and x['dest']==p and p not in staged,'duplicate/misbound staged path')
                need(r['kind']=='mask' and r['geometry']==[4,4] and
                     (r['bytes'],r['sha256'])==(n['bytes'],n['sha256']),'native vs role facts')
                staged.add(p)
                if verify_bytes:
                    dst=role/p; need(dst.is_file() and not dst.is_symlink() and
                          dst.stat().st_size==n['bytes'] and hb(dst)==n['sha256'],'staged size/digest')
    if verify_bytes:
        regular={p.relative_to(role).as_posix() for p in role.rglob('*') if not p.is_dir()}
        need(regular==staged,'unexpected or missing staged file')
    return len(expected),len(staged)

def synth_role(lp,f):
    summary={}
    with case_maker(f) as c:
        c.doc['classes']['Bird'][1]['frames'][1][0]=dict(c.rec,lamp=1)
        summary['literal_repeated_native_path']=gatefail(c.prep,'duplicate source mask path')
        need(not c.out.exists(),'failed source precheck created output')
    with case_maker(f) as c, patch.object(lp,'LAMPS',10):
        npath=c.source/c.rec['path']; raw=npath.read_bytes(); sign=hb(npath)
        native={'native-view-alpha':{'sha256':sign,'bytes':len(raw),'origin':'synthetic-view-native-A'}}
        links=[]
        for i,record in enumerate(c.doc['classes']['Bird']):
            for v in range(2):
                row=[]; record['frames'][v]=row
                for l in range(1,11):
                    x=native_for(i,v); dest=rp(i,v,l) if x is not None else None
                    links.append({'slot':[record['id'],v,l],'native':x,'dest':dest})
                    rec={'view_index':v,'lamp':l,'kind':'NoMask'}
                    if dest:
                        rec.update(kind='mask',path=dest,sha256=sign,bytes=len(raw),geometry=[4,4])
                    row.append(rec)
        # Commit all three independent descriptions *before* creating any slot.
        c.manifest.write_bytes(canon(c.doc)); pin=hb(c.manifest)
        pinset={k:h(canon(v)) for k,v in [('native_ledger',native),('crosswalk',links)]}
        pinset['role_manifest']=pin
        role=c.base/'staged-only'; need(not role.exists(),'role exists before pin')
        need(audit(c,native,links,role)==(40,10),'source preflight')
        fake=copy.deepcopy(links); fake[-1]['native']='different-authoritative-asset-same-bytes'
        twins=dict(native); twins[fake[-1]['native']]=dict(native['native-view-alpha'])
        summary['identical_bytes_wrong_source_id']=gatefail(lambda:audit(c,twins,fake,role),'native identity crosswalk')
        fake=copy.deepcopy(c.doc); fake['classes']['Bird'][0]['frames'][0][0]['kind']='mask'
        orig=c.doc; c.doc=fake
        summary['fabricated_mask_on_explicit_negative']=gatefail(lambda:audit(c,native,links,role),'explicit NoMask')
        c.doc=orig
        bad=copy.deepcopy(links); bad[-1]['slot']=bad[-2]['slot']
        summary['duplicate_or_missing_slot']=gatefail(lambda:audit(c,native,bad,role),'duplicate authority slot')
        role.mkdir(mode=0o700)
        for x in links:
            if x['dest'] is None: continue
            dst=role/x['dest']; dst.parent.mkdir(parents=True,exist_ok=True)
            with dst.open('xb') as o:o.write(raw)
            dst.chmod(0o400)
        fs=[p for p in role.rglob('*.png')]; inode=lambda p:(p.stat().st_dev,p.stat().st_ino)
        need(len(fs)==10 and len({inode(p) for p in fs})==10 and all(
            inode(p)!=inode(npath) and p.stat().st_nlink==1 and not p.is_symlink() and
            stat.S_IMODE(p.stat().st_mode)==0o400 for p in fs),'not independent read-only copies')
        need(audit(c,native,links,role,True)==(40,10),'post-copy audit')
        extra=role/'extra.png'; extra.write_bytes(raw)
        summary['unexpected_staged_file']=gatefail(lambda:audit(c,native,links,role,True),'unexpected or missing staged file')
        extra.unlink() # fixture contamination only; real staged evidence is never repaired.
        fs[0].chmod(0o600); fs[0].write_bytes(raw+b'synthetic corruption')
        summary['bad_staged_bytes']=gatefail(lambda:audit(c,native,links,role,True),'staged size/digest')
        fs[0].write_bytes(raw); fs[0].chmod(0o400) # fixture reset to before controlled negative
        need(audit(c,native,links,role,True)==(40,10) and hb(npath)==sign,'post-negative fixture')
        calls=[]; base=lp._mask
        def observe(root,rec):
            calls.append((rec['view_index'],rec['lamp'],rec['kind']))
            return base(root,rec) # observe only, do not change algorithm
        with patch.object(lp,'_mask',side_effect=observe):
            proof=c.prep(manifest_sha=pin,root=role)
        expect=[(v,l,'mask' if (i,v)==(1,1) else 'NoMask') for i in range(2) for v in range(2) for l in range(1,11)]
        need(calls==expect,'per-lamp resize order/multiplicity')
        pack=np.load(c.out/'Bird.npy',allow_pickle=False)
        need(proof['status']=='PASS' and int(pack.sum())==1 and bool(pack[1,1,0,0]),'frozen labelprep')
        for file in ('proof.json','labels.json'):
            out=(c.out/file).read_text()
            need(all(s not in out for s in c.ids+[c.rec['path'],'slots/','native-view-alpha']),'source identity exposed')
        need(hb(npath)==sign and hb(c.manifest)==pin,'source mutated')
        summary.update(two_object_test_fixture_only=True,native_masks=1,slot_files=10,explicit_no_mask=30,
                       expected_slot_visits=40,order_verified=True,distinct_regular_inodes=10,
                       source_inodes_shared=0,output_positive_pixels=1,original_preserved=True,
                       prepared_role_manifest_pinned_before_staging=True,toy_gate_metadata_patched=True,
                       frozen_labelprep_status=proof['status'],synthetic_precommitments=pinset)
    return summary

def geom(lp):
    # Independent scalar model of IEEE-754 center stepping vs the installed
    # Pillow nearest backend, tested through 10 input bitplanes per axis.
    A=1024; B=224; step=A/B; center=0.5*step; scalar=[]
    for _ in range(B):scalar.append(int(center)); center+=step
    scalar=np.asarray(scalar,dtype=np.int64); x=np.arange(A,dtype=np.uint16)
    X=np.zeros(B,dtype=np.uint16); Y=X.copy()
    for bit in range(10):
        v=(((x>>bit)&1)*255).astype(np.uint8)
        X|=(np.asarray(Image.fromarray(v[None,:]).resize((B,1),Image.Resampling.NEAREST))[0]!=0).astype(np.uint16)<<bit
        Y|=(np.asarray(Image.fromarray(v[:,None]).resize((1,B),Image.Resampling.NEAREST))[:,0]!=0).astype(np.uint16)<<bit
    need(np.array_equal(X,scalar) and np.array_equal(Y,scalar),'actual x/y nearest differs from pinned scalar model; stop')
    rational=((2*np.arange(B)+1)*A)//(2*B)
    ref=lambda x:np.array(x[np.ix_(scalar,scalar)]!=0)
    zeros=np.zeros((A,A),np.uint8); a=zeros.copy(); b=zeros.copy(); s=zeros.copy(); a[2,2]=s[2,2]=255
    # Known asymmetry, overlap, diagonal connectivity and 195/196-pixel cases.
    for v,u in [(6,57),(7,58),(0,0),(3,220),(220,3),(223,223)]:a[scalar[v],scalar[u]]=255
    for v,u in [(6,57),(5,57),(160,151),(160,152),(112,3)]:b[scalar[v],scalar[u]]=1
    for v in range(12,26):
        for u in range(65,79):a[scalar[v],scalar[u]]=255
    for off in range(195):b[scalar[49+off//15],scalar[90+off%15]]=1
    with tempfile.TemporaryDirectory() as td:
        p=Path(td).resolve()
        def mk(filename,arr):
            src=p/filename; Image.fromarray(arr).save(src)
            return dict(kind='mask',path=filename,sha256=hb(src),bytes=src.stat().st_size,geometry=[1024,1024])
        blank=lp._mask(p,{'kind':'NoMask'})
        v=lp._mask(p,mk('a.png',a)); w=lp._mask(p,mk('b.png',b)); one=lp._mask(p,mk('s.png',s))
        need(np.array_equal(v,ref(a)) and np.array_equal(w,ref(b)) and np.array_equal(one,ref(s)),'fixed _mask differs')
        need(not blank.any() and not np.array_equal(v,v.T),'empty/orientation fixture')
        both=v|w; need(np.array_equal(both,ref(a)|ref(b)) and np.array_equal(both,ref((a!=0)|(b!=0))),'OR')
        need(not np.array_equal(v,both) and np.count_nonzero(v&w)>0,'overlap/disjoint')
        # Binary connected-component oracle independent of scipy.ndimage.
        S=set(map(tuple,np.argwhere(both))); areas=[]
        while S:
            q=[S.pop()]; total=0
            while q:
                y,x=q.pop(); total+=1
                for dv in (-1,0,1):
                    for du in (-1,0,1):
                        z=(y+dv,x+du)
                        if z in S:S.remove(z);q.append(z)
            areas.append(total)
        toy=np.zeros((2,1,B,B),dtype=bool); toy[1,0]=both
        pop=lp.population(toy,np.array([0,1]))
        need(pop['regions']==len(areas) and pop['tiny']==sum(z<196 for z in areas) and 195 in areas and 196 in areas,'components/tiny')
        legacy=np.asarray(Image.fromarray(s).resize((B,B),Image.Resampling.BILINEAR))==255
        need(one.sum()==1 and legacy.sum()==0,'bilinear/nearest distinction')
        vbad=zeros.copy(); vbad[7,5]=127
        rec=mk('gray.png',vbad)
        egray=gatefail(lambda:lp._mask(p,rec),'mask is not binary')
        rec=mk('wrong-size.png',np.zeros((12,12),np.uint8))
        esize=gatefail(lambda:lp._mask(p,rec),'mask PNG geometry')
    return dict(geometry=[A,B],xy_bitplanes=20,xy_coordinate_assertions=448,scalar_reference_pass=True,
       x_y_little_endian_uint16_sha256=h(X.astype('<u2').tobytes()),rational_center_inequalities_each_axis=int((X!=rational).sum()),
       nearest_singleton_positive=1,historical_bilinear_eq255_singleton_positive=0,overlapping_and_disjoint=True,
       explicit_empty=True,asymmetric=True,or_matches_reference=True,visits_verified_in_order_separately=True,
       fused_synthetic_uint8_rowmajor_sha256=h(both.astype(np.uint8).tobytes()),synthetic_positive=int(both.sum()),
       regions8=len(areas),tiny_lt196=sum(s<196 for s in areas),area195_and196_verified=True,
       guard_rejections=[egray,esize])

def count_only():
    # Artificial positions, not true cohort memberships or mask distributions.
    nslots=0; paths=set(); native=Counter(); nomask=0
    for i in range(699):
        for j in range(12):
            for l in range(1,11):
                nslots+=1
                if 12*i+j<5080: native[(i,j)]+=1; paths.add((i,j,l))
                else: nomask+=1
    need(nslots==83880 and len(native)==5080 and len(paths)==50800 and set(native.values())=={10} and nomask==33080,'scale-only')
    return dict(synthetic_count_only=True,objects=699,views=8388,slots=nslots,native_keys=len(native),unique_role_slot_names=len(paths),explicit_NoMask=nomask,physical_scale_test=False)

def main():
    a=argparse.ArgumentParser(); a.add_argument('--checkout',type=Path,required=True); a.add_argument('--out',type=Path,required=True); args=a.parse_args()
    repo=args.checkout.resolve()
    need(gout(repo/'tools/task023/labelprep.py')=='9fda8f2aa300a399dedf20b178624d32c2cfe911','wrong frozen labelprep')
    sys.path.insert(0,str(repo))
    spec=importlib.util.spec_from_file_location('public_test_fixture',repo/'tests/task023/test_labelprep.py')
    f=importlib.util.module_from_spec(spec);spec.loader.exec_module(f)
    lp=f.lp
    tests=['test_pinned_authority','test_wrong_original_ids','test_prediction_incomplete_precedes_source',
           'test_historical_population_blocks','test_wrong_lamp','test_unknown_gray_rejected','test_path_escape']
    import unittest
    result=unittest.TestResult(); unittest.TestSuite(f.TestLabelPack(t) for t in tests).run(result)
    need(result.wasSuccessful() and result.testsRun==len(tests),'registered guard fixture failed')
    outcome=dict(schema='task023-synthetic-label-authority-design-v1',status='PASS_SYNTHETIC_ONLY',
      cloud_environment_only=True,python=platform.python_version(),pillow=pillow_version,numpy=np.__version__,scipy=scipy.__version__,
      frozen_producer='37173f5525f5bb9803bf1966cf1b1c9630539337',frozen_labelprep_git_blob=gout(repo/'tools/task023/labelprep.py'),
      frozen_labelprep_sha256=hb(repo/'tools/task023/labelprep.py'),public_fixture_git_blob=gout(repo/'tests/task023/test_labelprep.py'),
      public_fixture_sha256=hb(repo/'tests/task023/test_labelprep.py'),harness_sha256=hb(Path(__file__)),
      registered_negative_guards=tests,synthetic_role=synth_role(lp,f),full_geometry_synthetic=geom(lp),
      scale_arithmetic_fixture=count_only(),original_datasets_read=0,official_labelprep_invocations=0,
      official_pack_published=False,scoring_invocations=0,lc_windows_resource_usage=False,
      real_authority_status='NOT_CERTIFIED; preexisting source pins, custody attestation and actual real/local checks outstanding')
    with args.out.open('xb') as fh:fh.write(json.dumps(outcome,sort_keys=True,indent=2).encode()+b'\n')
    print(outcome['status'],hb(args.out),outcome['full_geometry_synthetic'])
if __name__=='__main__':main()
