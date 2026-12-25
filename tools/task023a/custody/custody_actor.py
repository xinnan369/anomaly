"""TASK-023A input custody only; do not import predictor or metric scorers."""
import csv, hashlib, hmac, io, json, os, re, stat, sys
from collections import Counter
from pathlib import Path, PurePosixPath

import numpy as np
from PIL import Image, __version__ as pillow
import scipy
from scipy.ndimage import label as cc

CL = ('Bird','Car','Cube','Dice','Doll','Holder','Motor','Ring','Teapot','Tube')
REL = '05abc5d03167354a7ef98541236b5c0bd00abadf'
ROLE = 'seen-eval-scoring-only'
SHAPE = (224,224)
PRODUCER = '37173f5525f5bb9803bf1966cf1b1c9630539337'
FREEZE = '7b721be6f516985ad17125b9bac970b5ef8be6bcee125533749aae7399df50ee'
PIN = {
 'source.json':'2a04100ac37b2259262253636863e0b231b9bfee3575bb25fd98b82b6347132c',
 'sharing.json':'595fcad0bb0ace056504b2780cb8687ad920a1221d646712a8cb667e613939d8',
 'ledger.json':'b473a5856a862a8fecb365d7caed5f17f1cfbc3900bccd3d21a86119b3cb4e37',
 'index.json':'2a5d5777d487b8e045c3ab55cfed50a2aa4358709173829ae53ad0c0e8b778d1',
 'secret.bin':'fcec3c84455be6069c1868241356f87ce6cb2d0e060f7bd9c224d3761559bff8',
 'order.csv':'5f507dd916928c7588058006b6001385dd7af519d08ba205d6ddd03bb1e42723',
 'historical.json':'161562f851d577f14ab7e3a7b8dc10a75d93bf91c4517a9d91fa5fd42e49fc46',
 'nearest.json':'eeff1aa8a86dc7ce96d82eb340cd29abf400cf978c4e0ec216837d048e9d0934',
 'source-provenance.json':'48dc205b70dd69dba13372c1900f9015c927b1feb746d7c25926aa7783cc7f48',
 'native-admission.json':'9c28b640843e8ccd0b9db552d37922ffcaeee51fea74a337880ac63ff0a9def4',
 'old-proof.json':'8d040b313ee506875edda6eeec28d21ec1d254a44772acabc55df2ff32e0a50d'}
SIZE_TOTAL={'H':(88383,5681,5645),'N':(282328,10174,10048)}
SPECS={c:(69 if c=='Holder' else 70)for c in CL}
STRUCT=np.ones((3,3),dtype=np.uint8)
class Stop(ValueError): pass
def check(v,m):
    if not v: raise Stop(m)
def hex64(v):return type(v)is str and re.fullmatch('[0-9a-f]{64}',v) is not None
def sha(b):return hashlib.sha256(b).hexdigest()
def filehash(p):
    with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def packed(x):return (json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()
def save(p,z):
    with Path(p).open('xb') as f:f.write(packed(z));f.flush();os.fsync(f.fileno())
    Path(p).chmod(0o400)
    return filehash(p)
def load(b):
    def uq(xs):
        d=dict(xs);check(len(d)==len(xs),'JSON_DUPLICATE');return d
    return json.loads(b,object_pairs_hook=uq)
def safe_rel(s):
    check(type(s)is str and s and not any(x in s for x in ('\\',':','\0','\r','\n')),'NATIVE_PATH')
    p=PurePosixPath(s)
    check(p.as_posix()==s and not p.is_absolute() and not ('..' in p.parts or '.' in p.parts) and p.suffix=='.png','NATIVE_PATH')
    return s
def spec(z,p='path'):
    ss=safe_rel(z[p]);check(hex64(z['sha256']) and type(z['bytes'])is int and 24<z['bytes'] and z['geometry']==[1024,1024],'NATIVE_SPEC')
    return (ss,z['sha256'],z['bytes'])
def get_inputs(base,pins,real=True):
    docs={}
    for n,d in pins.items():
        p=base/n
        check(p.resolve(strict=True)==p and p.is_file(),'INPUT_NODE')
        if real:check(bool(os.statvfs(p).f_flag&os.ST_RDONLY),'INPUT_WRITABLE')
        b=p.read_bytes();check(sha(b)==d,'INPUT_PIN')
        docs[n]=load(b) if n.endswith('.json') else b
    return docs
def opaque(key,c,x):
    return hmac.new(key,('TASK-023\0'+c+'\0'+x).encode('utf-8'),hashlib.sha256).hexdigest()
def label_chain(ids,labels):return sha(b''.join(bytes.fromhex(k)+bytes([y])for k,y in zip(ids,labels,strict=True)))
def bindings(source,idx,key,raw_order,sharing,ledger,sizes,normal,pins,release,freeze,strict=True):
    cats=tuple(sizes);S=set(cats)
    check(len(key)==32 and set(source)=={'schema','release','role','classes'} and source['schema']=='task023-label-source-v1' and source['role']==ROLE and source['release']==release,'SOURCE_AUTHORITY')
    check(set(source['classes'])==set(idx['classes'])==S and idx['schema']=='task023-predictions-v1' and idx['freeze_sha256']==freeze,'INDEX_COMMON')
    if strict:check(idx['producer_commit_sha']==PRODUCER and S==set(idx['diagnostic_seals'])==set(idx['class_seals']),'INDEX_SEALS')
    check(ledger['release']==sharing['release']==release and ledger['role']==sharing['role']==ROLE and ledger['source_manifest_sha256']==sharing['source_manifest_sha256']==pins['source.json'] and ledger['sharing_manifest_sha256']==pins['sharing.json'],'SOURCE_CROSS_PINS')
    check(ledger['schema']=='task023-native-mask-original-relations-v1' and sharing['schema']=='task023-native-mask-sharing-v1','LEDGER_SCHEMA')
    oldreg={};seenpaths=set();shared={}
    for rec in ledger['records']:
        tup=(rec['category'],rec['id'],rec['view_index']);sp=spec(rec,'role_path')
        check(tup not in oldreg and sp[0].casefold() not in seenpaths and rec['lamps']==list(range(1,11)),'SHARED_KEY')
        check(sp[0]==rec['publication_root']+'/'+safe_rel(rec['native_path']),'ORIGINAL_RELATION')
        oldreg[tup]=sp;seenpaths.add(sp[0].casefold())
    for rec in sharing['views']:
        tup=(rec['category'],rec['id'],rec['view_index'])
        check(tup not in shared and rec['lamps']==list(range(1,11)),'SHARE_DUP')
        shared[tup]=spec(rec)
    check(shared==oldreg,'LEDGER_DISAGREEMENT')
    reader=csv.DictReader(io.StringIO(raw_order.decode()))
    check(reader.fieldnames==['category','view','n','error','ids','source'],'ORDER_HEADER')
    bas={}
    for r in reader:
        k=(r['category'],int(r['view']))
        check(k not in bas and hex64(r['ids']) and hex64(r['source']),'ORDER_ROW')
        bas[k]=r
    check(set(bas)=={(c,v) for c in cats for v in range(12)},'ORDER_KEYS')
    classes={}; commands={};stats={};seen_raw=set();seen_alias=set(); used=set(); maskslots=0; nullslots=0
    for c in cats:
        rows=source['classes'][c];check(len(rows)==sizes[c],'SOURCE_CLASS_COUNT')
        ids=[];labels=[]; originals=[];requests=[];masks=0
        for item in rows:
            check(set(item)=={'id','label','frames'},'INPUT_FIELDS')
            x,y=item['id'],item['label']
            check(hex64(x) and x not in seen_raw and type(y)is int and y in (0,1),'SOURCE_ID_LABEL')
            pseud=opaque(key,c,x);check(pseud not in seen_alias,'ALIAS_REPEAT')
            originals.append(x);ids.append(pseud);labels.append(y);seen_raw.add(x);seen_alias.add(pseud)
            check(type(item['frames'])is list and len(item['frames'])==12,'VIEWS')
            rr=[]
            for v,lamps in enumerate(item['frames']):
                k=(c,x,v)
                check(type(lamps)is list and len(lamps)==10,'LAMP_COUNT')
                for l,z in enumerate(lamps,1):
                    check(type(z['view_index'])is int and type(z['lamp'])is int and (z['view_index'],z['lamp'])==(v,l),'LAMP_ORDER')
                if all(z['kind']=='NoMask'for z in lamps):
                    check(k not in shared and all(set(z)=={'kind','view_index','lamp'} for z in lamps),'MISSING_EXPLICIT_NOMASK')
                    rr.append(None);nullslots+=10
                else:
                    check(k in shared and k not in used and all(set(z)=={'view_index','lamp','kind','path','sha256','bytes','geometry'} and z['kind']=='mask' and spec(z)==shared[k]for z in lamps),'SLOT_NATIVE_BINDING')
                    rr.append(shared[k]);used.add(k);masks+=1;maskslots+=10
            requests.append(rr)
        oh=sha('\n'.join(originals).encode('utf-8'))
        for v in range(12):
            row=bas[c,v];check(int(row['n'])==len(ids) and row['ids']==oh,'HISTORICAL_ORDER_MISMATCH')
        check(ids==idx['classes'][c]['ids'] and labels.count(0)==normal[c],'HMAC_OR_LABEL_COUNT')
        classes[c]={'ids':ids,'labels':labels};commands[c]=requests
        stats[c]={'objects':len(ids),'normal':labels.count(0),'abnormal':labels.count(1),'views':len(ids)*12,'order_bindings':12,'id_label_sequence_sha256':label_chain(ids,labels),'source_views':masks,'source_slots':masks*10,'explicit_NoMask':(len(ids)*12-masks)*10}
    check(used==set(shared),'UNCONSUMED_NATIVE')
    return classes,commands,stats,{'files':len(shared),'bytes':sum(z[2] for z in shared.values()),'mask_slots':maskslots,'NoMask_slots':nullslots}
def native(root,s,visited,strict=True):
    path,expected,size=s;p=root/path
    check(p.resolve(strict=True)==p and p.is_relative_to(root),'SOURCE_REALPATH')
    fd=os.open(p,os.O_NOFOLLOW|os.O_CLOEXEC|os.O_RDONLY)
    with os.fdopen(fd,'rb')as f:
        a=os.fstat(fd);check(stat.S_ISREG(a.st_mode)and a.st_size==size and a.st_nlink==1 and (a.st_dev,a.st_ino)not in visited,'SOURCE_INODE_SIZE')
        if strict:check(stat.S_IMODE(a.st_mode)==0o400 and (os.statvfs(p).f_flag&os.ST_RDONLY),'SOURCE_ACCESS')
        b=f.read(size+1);t=os.fstat(fd);check(len(b)==size and a.st_mtime_ns==t.st_mtime_ns and a.st_ctime_ns==t.st_ctime_ns and sha(b)==expected,'SOURCE_ORIGINAL_HASH')
        visited.add((a.st_dev,a.st_ino))
    check(b.startswith(b'\x89PNG\r\n\x1a\n'),'SOURCE_PNG')
    with Image.open(io.BytesIO(b))as im:
        check(im.format=='PNG' and im.mode=='L' and im.size==(1024,1024) and getattr(im,'n_frames',1)==1,'SOURCE_L8')
        z=np.asarray(im);check(z.dtype==np.uint8 and z.shape==(1024,1024),'SOURCE_L8_ARRAY')
        return Image.fromarray((z!=0).astype(np.uint8)*255)
def branches(im):
    return (np.asarray(im.resize(SHAPE,Image.Resampling.BILINEAR))==255,
            np.asarray(im.resize(SHAPE,Image.Resampling.NEAREST))!=0)
def statmask(m):
    positive=int(np.count_nonzero(m))
    if not positive:return (0,0,0)
    lab,regions=cc(m,structure=STRUCT)
    return (positive,int(regions),int((np.bincount(lab.ravel())[1:]<196).sum()))
def streamcopy(src,dst):
    with src.open('rb')as a,dst.open('xb')as b:
        while block:=a.read(1024*1024):b.write(block)
        b.flush();os.fsync(b.fileno())
    dst.chmod(0o400)
def freeze_file(path):
    with Path(path).open('rb')as f:os.fsync(f.fileno())
    Path(path).chmod(0o400)
def render(out,root,nroot,classes,cmd,history,nearest,strict=True):
    """H independent generation; N retained file is used only if source and archive agree."""
    for z in ('H','N'):(out/z).mkdir(mode=0o700)
    by={z:{} for z in ('H','N')}; manifest={z:{} for z in ('H','N')};fail={z:[] for z in ('H','N')}; diff={};vis=set()
    zeros=np.zeros(SHAPE,dtype=bool)
    for c,rr in cmd.items():
        shape=(len(rr),12,*SHAPE);hp=out/'H'/(c+'.npy');npth=out/'N'/(c+'.npy')
        check(not hp.exists() and not npth.exists(),'OUTPUT_EXISTS')
        ah=np.lib.format.open_memmap(hp,mode='w+',dtype='?',shape=shape)
        his=history['classes'][c];refs=nearest['classes'][c]['actual']
        # A missing/damaged retained N is not silently replaced by on-the-fly N.
        nr=None
        try:
            old=nroot/(c+'.npy')
            check(old.is_file()and old.resolve(strict=True)==old and not old.is_symlink(),'N_RETAINED_MISSING')
            if strict:check(bool(os.statvfs(old).f_flag&os.ST_RDONLY)and not(stat.S_IMODE(old.stat().st_mode)&0o222),'N_RETAINED_NOT_READONLY')
            streamcopy(old,npth);check(filehash(npth)==refs['npy_file_sha256'],'N_FILE_PIN')
            nr=np.load(npth,mmap_mode='r',allow_pickle=False);check(nr.dtype==np.bool_ and nr.shape==shape and nr.flags.c_contiguous,'N_DTYPE_OR_SHAPE')
        except (Stop,FileNotFoundError,ValueError)as e:
            nr=None;fail['N'].append({'class':c,'reason':str(e) if type(e)is Stop else'N_RETAINED_READ'})
        hh=[hashlib.sha256(),hashlib.sha256()];vh=[hashlib.sha256(),hashlib.sha256()]
        sums=[[0,0,0],[0,0,0]];d=Counter({k:0 for k in ('intersection','union','different','H_only','N_only','empty_H','empty_N','empty_both','empty_to_nonempty','nonempty_to_empty')});n_match=True
        for i,row in enumerate(rr):
            for v,s in enumerate(row):
                if s is None:H=N=zeros
                else:H,N=branches(native(root,s,vis,strict))
                if nr is not None and not np.array_equal(nr[i,v],N):n_match=False
                ah[i,v]=H
                for j,m in enumerate((H,N)):
                    raw=m.tobytes(order='C');hh[j].update(raw);vh[j].update(hashlib.sha256(raw).digest())
                    totals=statmask(m)
                    if not classes[c]['labels'][i]:check(totals[0]==0,'NORMAL_WITH_FOREGROUND')
                    for k,val in enumerate(totals):sums[j][k]+=val
                inter=int(np.count_nonzero(H&N));ho=int(np.count_nonzero(H))-inter;no=int(np.count_nonzero(N))-inter
                he=not H.any();ne=not N.any()
                for k,val in dict(intersection=inter,union=inter+ho+no,different=ho+no,H_only=ho,N_only=no,empty_H=he,empty_N=ne,empty_both=he and ne,empty_to_nonempty=he and not ne,nonempty_to_empty=not he and ne).items():d[k]+=int(val)
        ah.flush();del ah;freeze_file(hp)
        # Re-read actual H array once; never accept an in-memory hash without verifying output.
        actual=np.load(hp,mmap_mode='r',allow_pickle=False)
        check(actual.shape==shape and actual.dtype==np.bool_ and actual.flags.c_contiguous,'H_ARRAY')
        stream=hashlib.sha256()
        for a in actual:stream.update(a.tobytes(order='C'))
        del actual
        for j,z in enumerate(('H','N')):
            rows=dict(zip(('positive','regions','tiny'),sums[j]));rows.update(objects=shape[0],views=shape[0]*12,mask_sha256=hh[j].hexdigest(),ordered_view_hash_chain_sha256=vh[j].hexdigest())
            e=his if z=='H'else refs
            same=all(rows[k]==e[k] for k in ('objects','views','positive','regions','tiny','mask_sha256'))
            if z=='H':same=same and stream.hexdigest()==rows['mask_sha256']
            else:same=same and (nr is not None) and n_match and rows['ordered_view_hash_chain_sha256']==refs['ordered_view_hash_chain_sha256']
            if not same:fail[z].append({'class':c,'reason':'RAW_PER_CLASS_SOURCE_OR_POPULATION_MISMATCH'})
            path=hp if z=='H'else npth
            if path.exists():
                fs=filehash(path);rows['npy_file_sha256']=fs
                manifest[z][c]={'path':f'{z}/{c}.npy','sha256':fs,'raw_sha256':rows['mask_sha256']}
            by[z][c]=rows
        del nr
        d['tiny_H']=sums[0][2];d['tiny_N']=sums[1][2];d['tiny_N_minus_H']=sums[1][2]-sums[0][2]
        diff[c]=dict(d)
    for z in ('H','N'):
        if strict and tuple(sum(r[k] for r in by[z].values())for k in ('positive','regions','tiny'))!=SIZE_TOTAL[z]:
            fail[z].append({'reason':'GLOBAL_POPULATION'})
        (out/z).chmod(0o500)
    return manifest,by,fail,diff,len(vis)
def verify_public(docs):
    proof=docs['old-proof.json'];source=docs['source-provenance.json'];role=docs['native-admission.json']
    check(proof['status']=='BLOCKED_MASK_SEMANTICS_MISMATCH' and proof['freeze_sha256']==FREEZE and proof['task_key_commitment_sha256']==PIN['secret.bin'] and proof['prediction_index_sha256']==PIN['index.json'],'OLD_STATE')
    check(source['status']=='INDEPENDENT_NATIVE_AUTHORITY_PLAN_PASS'and source['slots_checked']==83880 and source['source_file_authority_verified'] is True and source['publisher_metadata_sha256']=='7ac578bf7bef5148edccd318a55a73694eb9d216c87b7f9186a45e112ea27e43' and source['source_manifest_sha256']==PIN['source.json']and source['totals']['historical_bindings']==120,'OFFICIAL_SEEN_PROVENANCE')
    check(role['status']=='PASS_NATIVE_ROLE_ADMISSION_V2' and role['native_ledger_sha256']==source['native_ledger_sha256']==PIN['ledger.json']and role['sharing_manifest_sha256']==source['sharing_manifest_sha256']==PIN['sharing.json']and role['verified_native_files']==5080 and role['verified_native_bytes']==16969333,'AUTHORITY_NATIVE')
    check(docs['nearest.json']['source_commit_sealed_before_output_read'] is True and docs['nearest.json']['source_matched_classes']==10 and docs['nearest.json']['formal_manifest_sha256']is None,'N_PROVENANCE')
def main():
    base=Path('/in');out=Path('/out')
    from custody_namespace import check_role
    check_role('custody');check(sorted(os.listdir(out))==[],'OUTPUT_NOT_EMPTY')
    note=load((base/'claim.json').read_bytes());ad=load((base/'admission.json').read_bytes())
    check(note['role']=='task023a-custodian' and note['attempt']==1 and ad['status']=='ALLOW_TASK023A_CUSTODY_ONLY' and note['admission_sha256']==filehash(base/'admission.json') and ad['source_sha256']==filehash('/code/custody_actor.py') and ad['namespace_sha256']==filehash('/code/custody_namespace.py'),'ONE_NEW_CLAIM')
    check(sys.version.split()[0]=='3.11.11'and pillow=='10.4.0'and np.__version__=='1.26.4'and scipy.__version__=='1.13.0','RUNTIME')
    docs=get_inputs(base,PIN)
    verify_public(docs)
    classes,cmd,ident,scope=bindings(docs['source.json'],docs['index.json'],docs['secret.bin'],docs['order.csv'],docs['sharing.json'],docs['ledger.json'],SPECS,{c:20 for c in CL},PIN,REL,FREEZE)
    check(scope==dict(files=5080,bytes=16969333,mask_slots=50800,NoMask_slots=33080),'EXACT_5080_SCOPE')
    allowed={s[0]for rows in cmd.values()for row in rows for s in row if s is not None}
    root=Path('/native')
    actual=set()
    for p in root.rglob('*'):
        check(not p.is_symlink(),'ROLE_UNEXPECTED_LINK')
        if p.is_file():actual.add(p.relative_to(root).as_posix())
        else:check(p.is_dir(),'ROLE_UNEXPECTED_NODE')
    check(actual==allowed,'ROLE_PATH_SET')
    man,by,fail,diff,read=render(out,root,Path('/oldN'),classes,cmd,docs['historical.json'],docs['nearest.json'])
    check(read==5080,'PHYSICAL_READS')
    avail=[z for z in ('H','N')if not fail[z]]
    if not avail:
        save(out/'truth-scope-failure.json',{'schema':'task023a-both-truths-invalid-v1','failures':fail,'class_evidence':by,'identity':ident,'claim_sha256':filehash(base/'claim.json')})
        raise Stop('NO_VALID_TRUTH')
    ls={'schema':'task023a-labels-v1','prediction_index_sha256':PIN['index.json'],'freeze_sha256':FREEZE,'classes':classes,'available':avail,'masks':{z:man[z]for z in avail}}
    lm=save(out/'labels.json',ls)
    # Per-scope directories for invalid endpoints are retained at the custodian, never mounted for scoring.
    save(out/'custody-audit.json',dict(schema='task023a-custody-audit-v1',status='PASS' if len(avail)==2 else 'PARTIAL_SINGLE_TRUTH',available=avail,issue=74,baseline='P',protocol='retrospective',source=PIN['source.json'],index=PIN['index.json'],historical_order=PIN['order.csv'],claim_sha256=filehash(base/'claim.json'),admission_sha256=filehash(base/'admission.json'),labels_manifest_sha256=lm,source_hashes=PIN,identity=ident,label_chain_encoding='SHA256 of concatenated binary 32-byte ordered HMAC then one label byte for each row',mask_processing='L8 != 0 as 0/255; H BILINEAR ==255 vs N nearest !=0; OR ten identical independently bound lamps',source_views=scope['files'],source_bytes=scope['bytes'],explicit_NoMask=scope['NoMask_slots'],annotated_slots=scope['mask_slots'],class_view_bindings=120,order_hmac_rows=699,mask_records=by,failures=fail,difference=diff if len(avail)==2 else None,versions={'python':sys.version.split()[0],'numpy':np.__version__,'scipy':scipy.__version__,'pillow':pillow},new_training=0,new_inference=0,new_scores=0,new_custody_claims=1))
if __name__=='__main__':
    try:main()
    except BaseException as e:
        reason=str(e) if type(e)is Stop and re.fullmatch('[A-Z0-9_]+',str(e))else type(e).__name__
        try:save(Path('/out')/'custody-failure.json',dict(status='STOP_NO_RETRY',reason=reason))
        except BaseException:pass
        print(reason,file=sys.stderr);sys.exit(2)
