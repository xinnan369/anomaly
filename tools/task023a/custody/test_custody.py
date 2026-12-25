"""Synthetic-only TASK-023A custody fixtures and namespace simulation."""
import copy,csv,hashlib,io,json,os,shutil,subprocess,sys,tempfile
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import label
import custody_actor as a
import custody_namespace as ns

def ok(q,msg):
    if not q:raise RuntimeError(msg)
def writej(p,z):p.write_bytes(a.packed(z))
def fixture(base):
    root=base/'native';root.mkdir();(root/'toy').mkdir()
    spec={'Fiction':2};norm={'Fiction':1};key=b'x'*32
    x=[a.sha(b'fiction-A'),a.sha(b'fiction-B')]
    labs=[0,1];ids=[a.opaque(key,'Fiction',i)for i in x]
    frames=[];ledger=[];shared=[];rows=[];allH=[];allN=[]
    for i in range(2):
        item=[];hs=[];ns0=[]
        for v in range(12):
            lamp=[]
            if (i,v) in ((0,0),(1,0),(1,1),(1,2),(1,3)):
                zz=np.zeros((1024,1024),np.uint8)
                if i==1 and v==0:zz[50:850,100:440]=17;zz[100:700,700:703]=2;zz[300:305,500:504]=1
                if i==1 and v==1:zz[3:35,700:732]=1;zz[0:70,0:55]=255;zz[900:980,930:1024]=211
                if i==1 and v==2:zz[2::13,1::16]=9
                p=f'toy/sample-{i}-{v}.png';target=root/p
                Image.fromarray(zz).save(target)
                buf=target.read_bytes()
                s=dict(path=p,sha256=a.sha(buf),bytes=len(buf),geometry=[1024,1024])
                for l in range(1,11):lamp.append(dict(kind='mask',lamp=l,view_index=v,**s))
                shared.append(dict(category='Fiction',id=x[i],view_index=v,lamps=list(range(1,11)),**s))
                rec=dict(shared[-1]);del rec['path'];rec.update(role_path=p,publication_root='toy',native_path=p.split('/')[1]);ledger.append(rec)
                binary=(np.asarray(Image.open(io.BytesIO(buf)).convert('L'))>0).astype('uint8')*255
                h=np.asarray(Image.fromarray(binary).resize((224,224),Image.Resampling.BILINEAR))==255
                n=np.asarray(Image.fromarray(binary).resize((224,224),Image.Resampling.NEAREST))!=0
            else:
                for l in range(1,11):lamp.append(dict(kind='NoMask',lamp=l,view_index=v))
                h=n=np.zeros((224,224),dtype=bool)
            item.append(lamp);hs.append(h);ns0.append(n)
        rows.append(dict(id=x[i],label=labs[i],frames=item));allH.append(hs);allN.append(ns0)
    src={'schema':'task023-label-source-v1','release':'toy','role':a.ROLE,'classes':{'Fiction':rows}}
    so=a.sha(a.packed(src)); sh=dict(schema='task023-native-mask-sharing-v1',source_manifest_sha256=so,role=a.ROLE,release='toy',views=shared);shh=a.sha(a.packed(sh))
    led=dict(schema='task023-native-mask-original-relations-v1',source_manifest_sha256=so,sharing_manifest_sha256=shh,release='toy',role=a.ROLE,records=ledger)
    order='category,view,n,error,ids,source\n'+''.join('Fiction,%d,2,0,%s,%s\n'%(v,a.sha('\n'.join(x).encode()),'1'*64)for v in range(12))
    idx=dict(schema='task023-predictions-v1',classes={'Fiction':{'ids':ids}},freeze_sha256='2'*64)
    b=[src,idx,key,order.encode(),sh,led,spec,norm,dict(**{'source.json':so,'sharing.json':shh}),'toy','2'*64,False]
    A,N=np.asarray(allH),np.asarray(allN)
    old=base/'oldN';old.mkdir();np.save(old/'Fiction.npy',N,allow_pickle=False)
    def st(ar):
        regs=tiny=0;chain=hashlib.sha256()
        for aa in ar:
            for m in aa:
                rr,nn=label(m,structure=np.ones((3,3)));sizes=np.bincount(rr.ravel())[1:]
                regs+=nn;tiny+=int((sizes<196).sum());chain.update(hashlib.sha256(m.tobytes()).digest())
        return dict(objects=2,views=24,positive=int(ar.sum()),regions=int(regs),tiny=tiny,mask_sha256=a.sha(ar.tobytes()),ordered_view_hash_chain_sha256=chain.hexdigest())
    H0=st(A);N0=st(N);N0['npy_file_sha256']=a.filehash(old/'Fiction.npy')
    return b,root,old,{'classes':{'Fiction':H0}},{'classes':{'Fiction':{'actual':N0}}},A,N
def run_suite():
    checks=[]; rejects=[]
    with tempfile.TemporaryDirectory()as d:
        d=Path(d);b,root,old,H,N,ah,an=fixture(d)
        cls,cmd,ident,sc=a.bindings(*b)
        ok(sc['files']==5 and sc['mask_slots']==50 and sc['NoMask_slots']==190,'fixture counts')
        checks.append('row-by-row HMAC, metadata labels, empty abnormal view, and real all-zero native mask on normal')
        ok(ident['Fiction']['order_bindings']==12 and ident['Fiction']['id_label_sequence_sha256']==a.label_chain(cls['Fiction']['ids'],[0,1]),'opaque framing')
        checks.append('per-view existing order SHA and boundary-safe fixed-width ID-label joint commitment')
        for i in range(14):
            z=copy.deepcopy(b);rows=z[0]['classes']['Fiction']
            if i==0:z[1]['classes']['Fiction']['ids'].reverse()
            if i==1:z[2]=b'y'*32
            if i==2:rows[0]['label']=True
            if i==3:rows[0]['id']=rows[1]['id']
            if i==4:rows[1]['frames'][0][2]['lamp']=2
            if i==5:rows[1]['frames'][0][0]['view_index']=9
            if i==6:rows[1]['frames'][0][1]['path']='toy/another.png'
            if i==7:rows[1]['frames'][5][0]=dict(rows[1]['frames'][0][0])
            if i==8:rows[0]['frames'][0][0]['path']='../leak.png'
            if i==9:z[4]['views'].append(copy.deepcopy(z[4]['views'][0]))
            if i==10:z[5]['records'][0]['native_path']='wrong.png'
            if i==11:z[3]=z[3].replace(b'Fiction,11,',b'Fiction,10,')
            if i==12:z[3]=z[3].replace(a.sha('\n'.join(r['id']for r in rows).encode()).encode(),b'1'*64)
            if i==13:z[5]['records'][0]['role_path']=z[5]['records'][1]['role_path']
            try:a.bindings(*z)
            except a.Stop:rejects.append('reject_%02d'%i)
            else:raise AssertionError(('not rejected',i))
        out=d/'out';out.mkdir();man,st,fail,diff,vis=a.render(out,root,old,cls,cmd,H,N,False)
        ok(not any(fail.values()) and vis==5,'all synthetic')
        ok(np.array_equal(np.load(out/'H/Fiction.npy'),ah) and np.array_equal(np.load(out/'N/Fiction.npy'),an),'mask equivalence')
        f=diff['Fiction'];ok(f['different']==int(np.count_nonzero(ah^an)) and f['intersection']==int(np.count_nonzero(ah&an)) and f['union']==int(np.count_nonzero(ah|an)) and ah.sum()<an.sum(),'difference')
        checks+=['exact historical PIL BILINEAR ==255 vs NEAREST >0; anti-aliased gray/edge/grid/boundary','independent per-view SHA and byte-identical N .npy','class intersection union XOR H-only N-only and empty-view shifts']
        z=np.zeros((40,40),bool);z[1:14,1:16]=1;z[14,16]=1
        ok(a.statmask(z)==(196,1,0),'tiny cutoff & diagonal');z[14,16]=0;ok(a.statmask(z)==(195,1,1),'tiny <196')
        checks.append('8-connected diagonal joins; 195 tiny, 196 not tiny')
        HH=copy.deepcopy(H);HH['classes']['Fiction']['mask_sha256']='a'*64
        out=d/'partial';out.mkdir();m,ss,ff,dd,vis=a.render(out,root,old,cls,cmd,HH,N,False);ok(ff['H']and not ff['N'],'H fail remains N');checks.append('strict H mismatch allows verified N only')
        NN=copy.deepcopy(N);NN['classes']['Fiction']['actual']['ordered_view_hash_chain_sha256']='1'*64
        out=d/'oneH';out.mkdir();m,ss,ff,dd,vis=a.render(out,root,old,cls,cmd,H,NN,False);ok(not ff['H']and ff['N'],'N failure remains H');checks.append('N chain mismatch allows verified H only')
        out=d/'missingN';out.mkdir();(old/'Fiction.npy').rename(old/'held.npy');m,ss,ff,dd,vis=a.render(out,root,old,cls,cmd,H,N,False);ok(not ff['H']and ff['N'],'N missing remains H');checks.append('missing N is not silently regenerated')
        p=next(root.rglob('*.png'));p.write_bytes(b'fake')
        try:
            out=d/'corrupt';out.mkdir();a.render(out,root,old,cls,cmd,H,N,False)
        except a.Stop:checks.append('common corrupt original stops both')
        else:raise AssertionError('corrupt accepted')
    return {'schema':'task023a-custody-synthetic-v1','status':'PASS','checks':checks+rejects,'n':len(checks)+len(rejects),'real_file_reads':0,'scores':0}
def role_test(role):
    ns.check_role(role)
    # No scientific data. Unaccepted sources must not be visible and common inputs/secret must reject writes.
    for p in (Path('/in/source.json'),Path('/in/secret.bin')):
        try:
            fd=os.open(p,os.O_WRONLY|os.O_CLOEXEC)
        except OSError:pass
        else:os.close(fd);raise AssertionError('write access to read-only toy input')
    marker=Path('/out/toy-result.json');audit=run_suite() if role=='custody' else {'status':'PASS','scope':'isolated-metadata-only-toy','role':role}
    writej(marker,audit);print(json.dumps({'role':role,'status':'PASS','actual_samples_opened':0,'checks':audit.get('n')}))
def toy_role_setup(code,workspace,venv,pybase):
    workspace.mkdir(mode=0o700,exist_ok=False)
    paths={}
    for n in ns.IN:
        p=workspace/n;p.write_bytes(b'x'*32 if n=='secret.bin'else b'{}');paths[n]=str(p)
    nat=workspace/'native';nat.mkdir();old=workspace/'oldN';old.mkdir()
    for c in ns.CL:(old/(c+'.npy')).write_bytes(b'fixture')
    cf=workspace/'config.json';writej(cf,dict(inputs=paths,native=str(nat),oldN={c:str(old/(c+'.npy'))for c in ns.CL},code=str(code),venv=str(venv),pybase=str(pybase),purpose='synthetic'))
    ad=workspace/'admission.json';writej(ad,dict(status='ALLOW_TASK023A_CUSTODY_ONLY',synthetic=True,config_sha256=a.filehash(cf),source_sha256=a.filehash(code/'custody_actor.py'),namespace_sha256=a.filehash(code/'custody_namespace.py'),witness_sha256=a.filehash(code/'identity_witness.py'),tests_sha256=a.filehash(code/'test_custody.py')))
    return cf,ad
if __name__=='__main__':
    if len(sys.argv)==3 and sys.argv[1]=='--isolated':role_test(sys.argv[2])
    elif len(sys.argv)==5 and sys.argv[1]=='--role-toy':
        co=Path(__file__).resolve().parent; cf,ad=toy_role_setup(co,Path(sys.argv[2]),Path(sys.argv[3]),Path(sys.argv[4]))
        sys.exit(ns.once(cf,ad,a.filehash(ad),True))
    elif len(sys.argv)==6 and sys.argv[1]=='--public-canary':
        names=('old-proof.json','source-provenance.json','native-admission.json','nearest.json')
        docs={}
        for n,p in zip(names,sys.argv[2:],strict=True):
            b=Path(p).read_bytes();ok(a.sha(b)==a.PIN[n],'historical public raw receipt SHA');docs[n]=a.load(b)
        a.verify_public(docs)
        print(json.dumps({'status':'PASS','schema':'task023a-predata-public-canary-v1','receipts':{n:a.PIN[n]for n in names},'real_identity_key_source_masks_predictions_opened':0},sort_keys=True))
    else:print(json.dumps(run_suite(),sort_keys=True))
