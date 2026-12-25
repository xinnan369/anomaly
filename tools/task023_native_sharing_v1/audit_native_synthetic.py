"""Independent TASK-023 native-mask review; generated synthetic data only, CPU. No real labels/predictions."""
import argparse, ast, contextlib, copy, difflib, hashlib, hmac, importlib.util, json, os, platform, sys, tempfile
from pathlib import Path
from unittest import mock
import numpy as np
import PIL, scipy
from PIL import Image
from tools.task023 import labelprep as frozen, common, scoring, score, roles

def ok(test, desc):
    if not test: raise ValueError(desc)
    verdict[desc]=True
def h(b): return hashlib.sha256(b).hexdigest()
def g(b): return hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()
def canon(n):return ast.dump(n,include_attributes=False)
def find_def(t,k): return next(x for x in t.body if isinstance(x,ast.FunctionDef) and x.name==k)
def throw_if_not(op):
    try: op()
    except (ValueError,OSError): return True
    return False
def dump(p,doc):
    b=(json.dumps(doc,sort_keys=True,separators=(',',':'))+'\n').encode()
    p.write_bytes(b);return h(b)
def bfs_stats(a):
    cells=set(zip(*np.nonzero(a)));areas=[]
    while cells:
        component=[cells.pop()];n=0
        while component:
            y,x=component.pop();n+=1
            for yy in range(y-1,y+2):
                for xx in range(x-1,x+2):
                    if (yy,xx) in cells:
                        cells.remove((yy,xx));component.append((yy,xx))
        areas.append(n)
    return sorted(areas)
ap=argparse.ArgumentParser()
ap.add_argument('--compat',required=True)
ap.add_argument('--report')
a=ap.parse_args()
base=Path(a.compat).resolve(); sys.path.insert(0,str(base))
import labelprep_shared_native_v1 as updated
from native_shared_contract import NativeSharing
verdict={}; fields={}
pins={"__init__":"d5617bc6efe7eca333b30e41a4d873a5c1590ce5","labelprep":"9fda8f2aa300a399dedf20b178624d32c2cfe911","roles":"e20842b1ebbcd574250ba2579d76c75e91a7654c","scoring":"c46f8b21ec717d648b2caf2c989ae5722fd5576b","score":"2bcffc93d77ff57ac1c142d38c7c3056c457bd7d","common":"0b19b649c73e4fa35cf48505e3d2d0145ce31f2a","bind":"201855717ce7b9c430088c079017ebc2a5f2e3fc"}
folder=Path(frozen.__file__).parent
for name,sha in pins.items():
    raw=(folder/(name+'.py')).read_bytes()
    ok(g(raw)==sha,'parent_blob_'+name)
f0=Path(frozen.__file__); f1=Path(updated.__file__); t0=f0.read_text(); t1=f1.read_text()
fields.update(frozen_sha256=h(f0.read_bytes()),derived_sha256=h(f1.read_bytes()),contract_sha256=h((base/'native_shared_contract.py').read_bytes()))
ok(fields['derived_sha256']=='70215cb0e795885cebf0f0852cb682e6bcba7a7fae523ec900b0b171184c2aa1'and fields['contract_sha256']=='43046ec74dd38a970987db9833887145435bf110d98775ff9918dfc25e2b90c8','derived_contract_at_review')
diff=''.join(difflib.unified_diff(t0.splitlines(keepends=True),t1.splitlines(keepends=True),fromfile='frozen/tools/task023/labelprep.py',tofile='external/labelprep_shared_native_v1.py'))
ok(diff==(base/'labelprep_shared_native_v1.diff').read_text(),'saved_diff_is_independently_recomputed')
fields['diff_sha256']=h(diff.encode())
A,B=ast.parse(t0),ast.parse(t1)
for n in ('_class_shape','_records','_mask','_bind_index'):
    x=find_def(A,n);y=find_def(B,n)
    ok(ast.get_source_segment(t0,x)==ast.get_source_segment(t1,y),'byte_equal_'+n)
old=find_def(A,'prepare'); new=copy.deepcopy(find_def(B,'prepare'))
ok([r.arg for r in new.args.args[-2:]]==['sharing_manifest','sharing_manifest_sha'],'exact_two_extra_interface_arguments')
new.args.args[-2:]=[]
original_paths=next(v for v in ast.walk(old) if isinstance(v,ast.Assign) and ast.unparse(v)=='paths = set()')
original_dedup=next(v for v in ast.walk(old) if isinstance(v,ast.For) and ast.unparse(v.target)=='rec' and '_records' in ast.unparse(v.iter))
class UndoOnlyAllowed(ast.NodeTransformer):
    def visit_Assign(self,node):
        if ast.unparse(node)=="sharing = NativeSharing(root, output, manifest_path, source_manifest_sha, sharing_manifest, sharing_manifest_sha, key_path)":return original_paths
        return self.generic_visit(node)
    def visit_Expr(self,node):
        s=ast.unparse(node)
        if s=="sharing.consume(c, x, list(_records(r['frames'])))":return original_dedup
        if s=="sharing.finish()":return None
        return self.generic_visit(node)
ok(canon(old)==canon(UndoOnlyAllowed().visit(new)),'entire_prepare_AST_modulo_3_native_sites')
def scientific_loop(node):
    return next(v for v in ast.walk(node) if isinstance(v,ast.For) and ast.unparse(v.target)=='rec' and ast.unparse(v.iter)=='row')
ok(ast.get_source_segment(t0,scientific_loop(old))==ast.get_source_segment(t1,scientific_loop(find_def(B,'prepare'))),'byte_equal_true_per_lamp_loop')
ok(scoring.__file__ is not None and updated.population is scoring.population and updated.score is score and updated.common is common and updated.roles is roles,'frozen_runtime_imports')
fields['runtime']=[platform.python_version(),np.__version__,scipy.__version__,PIL.__version__]
ok(fields['runtime']==['3.11.11','1.26.4','1.13.0','10.4.0'],'actual_frozen_runtime_versions')
# Recover integer coordinate independently, from L-mode vertical and horizontal code images.
side,out=1024,224
x=np.arange(side,dtype=np.uint16)
mats=[]
for vertical in (False,True):
    axis=np.zeros((out,out),dtype='uint16')
    for b in range(10):
        code=(((x>>b)&1)*255).astype('uint8')
        plane=np.repeat(code[:,None],side,axis=1) if vertical else np.repeat(code[None,:],side,axis=0)
        seen=np.asarray(Image.fromarray(plane).resize((out,out),resample=Image.Resampling.NEAREST))
        axis |= ((seen==255).astype('uint16')<<b)
    mats.append(axis)
delta=side/float(out); loc=delta/2; scalar=[]
for _ in range(out):
    scalar.append(int(loc));loc+=delta
axis=np.array(scalar,dtype=np.uint16)
ok(np.array_equal(mats[0],np.broadcast_to(axis,(out,out))) and np.array_equal(mats[1],np.broadcast_to(axis[:,None],(out,out))),'actual_all_20_L_planes_match_scalar_xy_entire_image')
fields['axis_u16le_sha256']=h(axis.astype('<u2').tobytes())
fields['rational_center_disagreements_per_axis']=int(np.count_nonzero(axis!=np.array([((2*i+1)*side)//(2*out)for i in range(out)])))
ok(fields['rational_center_disagreements_per_axis']==25,'ties_not_ideal_rational_shortcut')
# Explicitly separate window so original WSL/roles inputs are never opened in this script.
with tempfile.TemporaryDirectory(prefix='s23-synthetic-independent-') as tmp:
    tmp=Path(tmp); root=tmp/'synthetic_source'; root.mkdir(); dest=tmp/'labels-pack'
    chosen=np.zeros((out,out),bool)
    chosen[12:25,5:20]=1       # 13 x 15 = 195
    chosen[100:114,100:114]=1  # 14 x 14 = 196
    chosen[222,0]=1;chosen[223,1]=1 # diagonal touching boundary, 8-connected
    ok(bfs_stats(chosen)==[2,195,196],'independent_8_connected_195_196_and_border')
    pix=np.zeros((side,side),dtype='uint8'); iy,ix=np.nonzero(chosen)
    pix[axis[iy],axis[ix]]=255
    # Foreground away from every sampled pair must not contribute. It is not a real annotation.
    pix[0,0]=255; pix[-1,-1]=255
    img=root/'synthetic.png'; Image.fromarray(pix).save(img); data=img.read_bytes()
    meta=dict(path='synthetic.png',sha256=h(data),bytes=len(data),geometry=[1024,1024])
    views=lambda:[[dict(kind='NoMask',view_index=v,lamp=k) for k in range(1,11)] for v in range(12)]
    v0,v1=views(),views(); v1[0]=[dict(view_index=0,lamp=k,kind='mask',**meta) for k in range(1,11)]
    p=tmp/'synthetic-label-manifest.json'; sp=tmp/'synthetic-sharing.json'; kp=tmp/'synthetic-key.bin'
    key=bytes(range(32)); kp.write_bytes(key)
    ids=['synthetic-negative','synthetic-positive']; cat='Bird'
    src=dict(schema=frozen.SOURCE_SCHEMA,role=frozen.ROLE,release=common.CFG['release'],classes={cat:[dict(id=ids[0],label=0,frames=v0),dict(id=ids[1],label=1,frames=v1)]}); sh=dump(p,src)
    dec=dict(schema='task023-native-mask-sharing-v1',role=frozen.ROLE,release=common.CFG['release'],source_manifest_sha256=sh,
             views=[dict(category=cat,id=ids[1],view_index=0,lamps=list(range(1,11)),**meta)])
    dh=dump(sp,dec)
    actual=frozen._mask(root,v1[0][0])
    ok(np.array_equal(chosen,actual) and np.array_equal(pix[np.ix_(axis,axis)]>0,actual),'frozen_real_PNG_NEAREST_matches_independent_expected')
    labels=np.array([0,1]); expected=dict(n=2,normal=1,abnormal=1,positive=393,views=24,regions=3,tiny=2)
    fake_idx={'classes':{cat:{'ids':[hmac.new(key,('TASK-023\0'+cat+'\0'+s).encode(),hashlib.sha256).hexdigest() for s in ids]}}}
    calls=[]
    def trace(r,s):
        calls.append((s['kind'],s['view_index'],s['lamp']));return frozen._mask(r,s)
    # For this synthetic tiny cohort only, substitute expected fixture shape/population
    # and replace the already separately audited prediction opening with our in-memory IDs.
    args=(tmp/'freeze.json','a'*64,tmp/'idx.json','b'*64,root,p,sh,kp,dest,sp,dh)
    with contextlib.ExitStack() as stack:
        for k,val in dict(CL=(cat,),_class_shape=lambda c:(2,12,224,224),NORMAL_PER_CLASS=1, EXPECTED_POPULATION=expected,
               _bind_index=lambda *a:(tmp/'freeze.json',dict(producer_commit_sha='synthetic'),fake_idx),
               order_hash=lambda role,c:h('\n'.join(ids).encode()),_mask=trace).items(): stack.enter_context(mock.patch.object(updated,k,val))
        proof=updated.prepare(*args)
    pk=np.load(dest/(cat+'.npy'),allow_pickle=False)
    ok(proof['status']=='PASS' and proof['population']==expected and np.array_equal(pk[1,0],chosen) and not pk[0].any() and not pk[1,1:].any(),'actual_derived_synthetic_pack_unchanged_pixel_population')
    ok(calls==[(r['kind'],r['view_index'],r['lamp'])for vv in(v0,v1)for view in vv for r in view],'240_ordered_accesses_without_view_cache')
    fields['synthetic_lamp_calls']=len(calls);fields['synthetic_population']=proof['population']
    ok(h(np.ascontiguousarray(pk,dtype=np.bool_).tobytes())!=h((dest/(cat+'.npy')).read_bytes()),'np_header_hash_not_raw_boolean_sha')
    # Execute the production inner loop unmodified; independently different lamp pixels
    # prove OR and disprove last-lamp/AND behavior. No copies or real masks are fabricated.
    code=compile(ast.fix_missing_locations(ast.Module(body=[scientific_loop(find_def(B,'prepare'))],type_ignores=[])),'<published inner lamp loop>','exec')
    events=[]; truth=np.zeros((out,out),bool)
    def tags(r,s):
        z=np.zeros((out,out),bool); z[s['lamp'],out-s['lamp']]=True; events.append(s['lamp']);return z
    for k in range(1,11): truth[k,out-k]=1
    state={'root':root,'_mask':tags,'row':v1[0],'fused':np.zeros((out,out),bool)}
    exec(code,state)
    ok(events==list(range(1,11)) and np.array_equal(state['fused'],truth),'unaltered_actual_loop_ORs_all_10_distinguishable_lamp_contributions')
    def contract(d,frames=None,verify_pixels=False):
        dg=dump(sp,d); m=NativeSharing(root,tmp/'x',p,sh,sp,dg,kp)
        paths=(v0,v1) if frames is None else frames
        for i,v in enumerate(paths):
            m.consume(cat,ids[i],list(frozen._records(v)))
        m.finish()
        if verify_pixels:
            for v in paths:
                for row in v:
                    for r in row:
                        if r['kind']=='mask': frozen._mask(root,r)
    contract(copy.deepcopy(dec));ok(True,'matched_independently_declared_native_shared_and_empty')
    def bad(name,mutation):
        dj=copy.deepcopy(dec); ff=[copy.deepcopy(v0),copy.deepcopy(v1)]
        mutation(dj,ff);ok(throw_if_not(lambda:contract(dj,ff,True)), name)
    bad('reject_undeclared',lambda d,f:d.update(views=[]))
    bad('reject_mixed',lambda d,f:f[1][0].__setitem__(4,dict(kind='NoMask',view_index=0,lamp=5)))
    bad('reject_wrong_order',lambda d,f:f[1][0].reverse())
    bad('reject_missing_lamp',lambda d,f:f[1][0].pop())
    bad('reject_wrong_digest_single_slot',lambda d,f:f[1][0][0].update(sha256='f'*64))
    bad('reject_wrong_bytes_single_slot',lambda d,f:f[1][0][0].update(bytes=999))
    bad('reject_wrong_geometry',lambda d,f:f[1][0][0].update(geometry=[224,224]))
    bad('reject_wrong_source_path_single_slot',lambda d,f:f[1][0][0].update(path='other.png'))
    bad('reject_ordered_lamp_declaration_missing_one',lambda d,f:d['views'][0]['lamps'].pop())
    bad('reject_positive_declared_empty',lambda d,f:d['views'][0].update(id=ids[0]))
    bad('reject_cross_category',lambda d,f:d['views'][0].update(category='Tube'))
    bad('reject_cross_view',lambda d,f:d['views'][0].update(view_index=1))
    bad('reject_pinned_sidecar_wrong_binding',lambda d,f:d.update(source_manifest_sha256='f'*64))
    bad('reject_unexpected_source_fields',lambda d,f:f[1][0][0].update(extra=1))
    bad('reject_non_native_lexical_path',lambda d,f:d['views'][0].update(path='sub/../synthetic.png'))
    def wrong_all(d,f):
        d['views'][0]['sha256']='c'*64
        for r in f[1][0]:r['sha256']='c'*64
    bad('reject_unanimously_wrong_digest_against_original_PNG',wrong_all)
    os.link(img,root/'other.png')
    def alias(d,f):
        d['views'].append(dict(d['views'][0],view_index=1,path='other.png'))
        f[1][1]=[dict(r,view_index=1,path='other.png') for r in f[1][0]]
    bad('reject_different_names_same_physical_inode',alias)
    ok(throw_if_not(lambda:NativeSharing(root,tmp/'x',p,sh,sp,'f'*64,kp)),'reject_untrusted_sharing_file')
    os.chmod(dest,0o700)
fields['checks_total']=len(verdict)
result=dict(schema='task023-independent-native-code-review-v1',status='PASS_SYNTHETIC_AND_STATIC_ONLY',real_access={'labels':False,'predictions':False,'model':False,'formal_score':False},measurements=fields,checks=verdict)
if a.report:
    with Path(a.report).open('x',encoding='utf-8') as f:json.dump(result,f,sort_keys=True,indent=2);f.write('\n')
print(json.dumps(dict(status=result['status'],**fields),sort_keys=True))
