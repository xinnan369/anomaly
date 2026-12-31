"""Fail-closed CSEM v0.2.0 archive intake. No network or guessing source identities.

Native layout follows Zenodo v0.2.0 and publisher's DataIterator
(DawyD/illumination-preserving-rotations/data/dataloader.py): Train/Test/<sample>,
<prefix>_<sample>_<illuminationNr>.png; *_segmentation.png is product foreground,
*_mask.png is defect truth. Native parser fails closed on any other layout,
ambiguous labels, duplicate identity, missing lamps or inconsistent metadata.
Optional reviewed CSV mapping is for a documented metadata ambiguity, not
a mechanism for choosing lamps or changing test subsets.
"""
import argparse
import csv
import hashlib
import hmac
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import tarfile
import gzip
import io
from collections import defaultdict, Counter
import numpy as np

CLASSES=('gear','screw')
LAMPS=tuple(range(501,513))
MD5={'gear':'9a896591ff69fc0d64ee93458e6ad924','screw':'3c2c97d986be8475877ecff1b43ddc0d'}
COUNTS={'train':(16,0),'test':(19,19)}
FIELDS=('category','object_id','official_split','defect','light_id','frame_member',
        'mask_member','view','exposure','batch')
IMAGE_SUFFIXES={'.png','.jpg','.jpeg','.bmp','.tif','.tiff'}
def need(ok,msg):
    if not ok: raise ValueError(msg)

def sha(path,algorithm='sha256'):
    h=hashlib.new(algorithm)
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(4*1024*1024),b''): h.update(chunk)
    return h.hexdigest()

def name_ok(s):
    while s.startswith('./'): s=s[2:]
    p=PurePosixPath(s)
    need(s and not p.is_absolute() and '\\' not in s and ':' not in s and
         not any(x in ('.','..','') for x in s.rstrip('/').split('/'))
         and not any(x.endswith(('.', ' ')) for x in p.parts),'unsafe archive member')
    return str(p)

def dump(p,obj):
    with Path(p).open('x',encoding='utf-8',newline='\n') as f:
        json.dump(obj,f,sort_keys=True,indent=2,allow_nan=False)
        f.write('\n')

def load(p):
    def pairs(a):
        need(len(a)==len(dict(a)),'duplicate JSON key')
        return dict(a)
    return json.loads(Path(p).read_text(encoding='utf8'),object_pairs_hook=pairs)

def audit_tar(path,category,official=True):
    """Hash and validate compressed stream CRC + member names. No image decoding."""
    p=Path(path)
    need(category in CLASSES and p.is_file() and not p.is_symlink(),'archive identity')
    md5=sha(p,'md5')
    need(not official or md5==MD5[category],'wrong publisher MD5')
    members={}; folded=set()
    with tarfile.open(p,'r|gz') as t:
        for m in t:
            if m.isdir() and m.name in ('.','./'): continue
            key=name_ok(m.name)
            need(m.isfile() or m.isdir(),'non-regular archive entry')
            need(key.casefold() not in folded,'ambiguous path or duplicate tar member')
            folded.add(key.casefold())
            if m.isfile(): members[key]=m.size
    # tarfile may stop at first end marker: gzip must reach its trailer.
    with gzip.open(p,'rb') as f:
        while f.read(8*1024*1024): pass
    return dict(category=category,bytes=p.stat().st_size,md5=md5,sha256=sha(p),
                members=members,crc_pass=True,official=official)

def rows(p,fields):
    with Path(p).open(encoding='utf-8-sig',newline='') as f:
        r=csv.DictReader(f)
        need(r.fieldnames is not None and set(r.fieldnames)==set(fields)
             and len(r.fieldnames)==len(fields),'metadata header')
        out=list(r)
    need(all(None not in x and all(v is not None for v in x.values()) for x in out),'malformed csv')
    return out

def calibrated_lamps(path):
    """Normalized crosscheck from both official tables, not a guessed geometry.
    Input includes official numeric ID plus corresponding nonzero direction and
    nonnegative intensity. Must cover elevation 5 (12 directions)."""
    out={}
    for row in rows(path,('light_id','x','y','z','intensity')):
        l=int(row['light_id'])
        if l not in LAMPS: continue
        need(l not in out,'duplicate calibration light')
        a=np.array([float(row[k]) for k in ('x','y','z','intensity')],float)
        need(np.isfinite(a).all() and np.linalg.norm(a[:3])>0 and a[3]>0,'invalid calibrated illumination')
        out[l]=a
    need(set(out)==set(LAMPS),'missing elevation-five calibrated lights')
    n={tuple(np.round(a[:3]/np.linalg.norm(a[:3]),9)) for a in out.values()}
    need(len(n)==len(LAMPS),'duplicate direction')
    return out

def _light_table(data, header):
    """Read the exact publisher header; retain original numeric row/column order."""
    f=io.BytesIO(data)
    need(f.readline().rstrip(b'\r\n')==header,'unverified official light table header')
    values=np.loadtxt(f,delimiter=',',comments=None,ndmin=2)
    need(values.shape==(108,len(header.split(b','))),'official light table dimensions')
    return values

def _native_mask(im):
    """The author's dedicated defect mask: native luminance plane, not product foreground.
    R3: author's AUC(PR) casts normalized nonnegative luminance to bool,
    i.e. zero vs. nonzero. Same support before and after the prediction seal.
    """
    need(im.format=='PNG' and im.size==(512,512),'wrong native mask format/shape')
    need(im.mode in ('1','L','LA'),'unverified mask encoding')
    v=np.asarray(im)
    if im.mode=='LA': v=v[...,0]  # publisher uses the luminance channel, not alpha
    need(v.ndim==2 and v.dtype in (np.dtype('uint8'),np.dtype('bool')),'unverified mask encoding')
    return v.astype(np.bool_,copy=False)  # equivalent to bool(v / 255.) for validated uint8/bool

def _custody_labels(archive, paths):
    """Custody role only; return one bit per named source mask in this process's memory.
    Do not log IDs, paths, pixels or per-object bits; never use frame/foreground pixels.
    """
    from PIL import Image
    out={}
    with tarfile.open(archive,'r|gz') as tf:
        for m in tf:
            if not m.isfile(): continue
            k=name_ok(m.name)
            if k not in paths: continue
            need(k not in out and k.endswith('_mask.png') and 0<m.size<=2*1024*1024,
                 'missing, duplicated or unexpected dedicated mask')
            with tf.extractfile(m) as f: data=f.read()
            need(len(data)==m.size,'short dedicated mask')
            with Image.open(io.BytesIO(data)) as im: out[k]=bool(_native_mask(im).any())
    need(set(out)==set(paths),'not every requested dedicated mask was checked')
    return out

def _counts(count):
    return {k:{name:int(count[k,d]) for name,d in [('normal',False),('defective',True)]} for k in ('Train','Test')}

def _vault(dst):
    """Custody-only sibling; never an input to the fit or prediction role."""
    return dst.parent/(dst.name+'.custody')

def _truth_commitment(salt,bits):
    # Entire blinded collection, not guessable standalone per-item hashes. No clear test bits persisted.
    payload=json.dumps(sorted((k,int(v)) for k,v in bits.items()),separators=(',',':')).encode('ascii')
    return hmac.new(salt,b'task025c-r2-labels\0'+payload,hashlib.sha256).hexdigest()

def _native_metadata(archive, inventory, category):
    """Custody-only native intake. Do not open any RGB/grayscale test frame."""
    ALL=tuple(e*100+a for e in range(1,10) for a in range(1,13))
    allowed=set(ALL)
    buckets=defaultdict(list)
    parents=set()
    for f in inventory:
        p=PurePosixPath(f)
        split_ix=[i for i,v in enumerate(p.parts[:-1]) if v in ('Train','Test')]
        if not split_ix: continue
        need(len(split_ix)==1,'ambiguous public split directory')
        i=split_ix[0]
        need(len(p.parts)==i+3,'unexpected annotated directory depth')
        parents.add(str(PurePosixPath(*p.parts[:i])))
        buckets[(p.parts[i],p.parts[i+1])].append(p)
    need(len(parents)==1 and len(buckets)==70,'not official 70 annotated objects')
    root=PurePosixPath(next(iter(parents)))
    names={k:str(root/k) for k in ('light_vectors.csv','light_intensities.csv')}
    need(set(names.values())<=set(inventory),'published illumination metadata missing')
    metadata={}
    with tarfile.open(archive,'r|gz') as tf:
        for m in tf:
            if m.isdir(): continue
            k=name_ok(m.name)
            if k in names.values():
                need(m.isfile() and m.size<=1024*1024,'unexpected light table size')
                metadata[k]=tf.extractfile(m).read()
    need(set(metadata)==set(names.values()),'missing physical lights table')
    v=_light_table(metadata[names['light_vectors.csv']],b'x,y,z')
    intensity=_light_table(metadata[names['light_intensities.csv']],b'intensity')[:,0]
    need(v.shape==(108,3) and intensity.shape==(108,) and np.isfinite(v).all() and
         np.isfinite(intensity).all() and (intensity>=0).all() and (intensity<=127).all(),
         'official table dimensions/range')
    lights={code:np.r_[v[i],intensity[i]] for i,code in enumerate(ALL) if code in LAMPS}
    need(all(np.linalg.norm(a[:3])>0 and a[3]>0 for a in lights.values()),'inactive selected light')
    need(len({tuple(np.round(a[:3]/np.linalg.norm(a[:3]),9)) for a in lights.values()})==12,'repeated directions')
    normalized=[]; structural={}; mask_paths=set()
    seen=set()
    count=Counter()
    for (split,sample),files in sorted(buckets.items()):
        need(sample not in seen,'official split duplicate physical sample ID')
        seen.add(sample)
        # Sample naming identifies source objects only, never their defect labels.
        need(re.fullmatch(r'(?:defect_)?[0-9]+',sample) is not None,'unverified sample identifier naming')
        segs=[p for p in files if p.name.endswith('_segmentation.png')]
        need(len(segs)==1,'foreground segmentation identity ambiguous')
        seg=segs[0]
        prefix=seg.name.split('_')[0]
        stem=prefix+'_'+sample
        need(seg.name==stem+'_segmentation.png','foreground naming mismatch')
        mask=str(seg.parent/(stem+'_mask.png'))
        need(mask in inventory and {str(x) for x in files if x.name.endswith('_mask.png')}=={mask}
             and mask not in mask_paths,'missing, shared or ambiguous dedicated defect mask')
        mask_paths.add(mask)
        frames={}
        for p in files:
            if not p.name.startswith(stem+'_'): continue
            x=p.name[len(stem)+1:]
            if re.fullmatch(r'[0-9]{3}[.]png',x):
                lamp=int(x[:3]); need(lamp not in frames and lamp in allowed,'duplicate/unexpected light')
                frames[lamp]=str(p)
        need(set(frames)==allowed,'publisher 108 unique images not verified')
        structural[split,sample]=(mask,frames)
    labels=_custody_labels(archive,mask_paths)
    for (split,sample),(mask,frames) in sorted(structural.items()):
        defect=labels[mask]; count[split,defect]+=1
        if split=='Train' and defect: continue
        for l in LAMPS:
            normalized.append(dict(category=category,object_id=sample,official_split=split.lower(),
                defect=str(int(defect)),light_id=str(l),frame_member=frames[l],
                mask_member=mask if split=='Test' and mask in inventory else '',
                view='0',exposure='single',batch='unknown'))
    return normalized,lights,{k:hashlib.sha256(b).hexdigest() for k,b in metadata.items()},_counts(count)

def validate_mapping(mapping, lights, inventories, *, official=True):
    groups=defaultdict(list)
    frames=set(); mask_owner={}
    for row in mapping:
        c=row['category']; spl=row['official_split']; oid=row['object_id']
        defect=row['defect']; lamp=int(row['light_id'])
        need(c in CLASSES and spl in COUNTS and oid and defect in ('0','1'),'bad object/split/label')
        # only adjudicated included rows; excluded cohorts never enter this file
        need(not(spl=='train' and defect=='1'),'training anomalies excluded')
        need(lamp in lights[c] and row['view'] and row['exposure'],'unresolved view/light/exposure')
        frame=name_ok(row['frame_member'])
        # the explicit provenance table is needed; filenames alone never establish identity.
        need(frame in inventories[c] and Path(frame).suffix.lower() in IMAGE_SUFFIXES,'missing/unrecognized image')
        need((c,frame) not in frames,'duplicate frame path')
        frames.add((c,frame))
        mask=row['mask_member']
        if spl=='train':
            need(not mask,'training mask must stay excluded')
        elif defect=='1':
            need(bool(mask),'anomaly lacks physical mask')
        if mask:
            mask=name_ok(mask)
            need(mask in inventories[c] and Path(mask).suffix.lower() in IMAGE_SUFFIXES,'mask missing')
            need(mask_owner.setdefault((c,mask),(c,oid))==(c,oid),'mask shared across physical items')
        groups[c,oid].append(row)
    need(set(frames).isdisjoint(mask_owner),'image/mask path overlap')
    for key,g in groups.items():
        need(len(g)==len(LAMPS) and set(int(r['light_id']) for r in g)==set(LAMPS),'missing/duplicated light')
        for k in ('official_split','defect','view','exposure','batch','mask_member'):
            need(len({r[k] for r in g})==1,'inconsistent per-item '+k)
    for c in CLASSES:
        count=Counter((g[0]['official_split'],int(g[0]['defect'])) for (cat,_),g in groups.items() if cat==c)
        if official:
            need(count==Counter({('train',0):16,('test',0):19,('test',1):19}),'official count mismatch: '+c)
        else:
            need(count[('train',0)]==16 and count[('test',0)]>0 and count[('test',1)]>0,'fixture count mismatch')
    return groups

def _unpack(archive, requests, expected, root):
    """Read only exact selected regular members, with canonical destination paths."""
    root=Path(root).resolve()
    got={}
    if not requests: return got
    with tarfile.open(archive,'r|gz') as t:
        for m in t:
            if m.isdir(): continue
            key=name_ok(m.name)
            if key not in requests: continue
            need(m.isfile() and m.size==expected[key],'archive drift')
            dest=Path(requests[key])
            need(dest.resolve().is_relative_to(root) and not dest.exists(),'unsafe/existing destination')
            dest.parent.mkdir(parents=True,exist_ok=True)
            rc=hashlib.sha256(); n=0
            with t.extractfile(m) as ff, dest.open('xb') as out:
                for b in iter(lambda:ff.read(1024*1024),b''):
                    out.write(b); rc.update(b); n+=len(b)
            need(n==m.size,'short member')
            got[key]=dict(sha256=rc.hexdigest(),bytes=n)
    need(set(got)==set(requests),'not all selected members present')
    return got

def _prior_blind_namespace(previous,dst,official):
    """Custody-only fixed retry. No previous map values or scores are opened."""
    prior=Path(previous)
    need(not prior.is_symlink() and prior.resolve().parent==dst.parent and prior.resolve()!=dst and prior.is_dir(),
         'different sibling prior blind intake required')
    prior=prior.resolve()
    need(not any((prior/k).exists() for k in ('seal.json','mask_seal.json','private_truth/unblinded','aggregate/aggregate.json')),
         'previous custody is not eligible for a pre-unblinding retry')
    receipt=load(prior/'custody_receipt.json')
    ix=_vault(prior)/'index.json'
    need(not _vault(prior).is_symlink() and not ix.is_symlink() and sha(ix)==receipt['index_sha256'] and
         receipt.get('mask_decoding')=='R3_AUTHOR_AUC_BOOLEAN_SUPPORT','previous custody binding invalid')
    old={k:sha(prior/('manifest_'+k+'.json')) for k in ('fit','cal','test')}
    if official:
        pinned='1fed0066692e5d8cc47016c36cd378eced451193'
        need(receipt['role']=='R2_NATIVE_BLIND_CUSTODY' and load(prior/'code.json')['commit']==pinned,'unverified old freeze')
        prev_fit=load(prior/'fit_cache'/'frozen.json')  # input digests only; no test predictions
        need(prev_fit['state']=='FROZEN_PRETEST' and prev_fit['manifests']==old and
             prev_fit['custody_sha256']==sha(prior/'custody_receipt.json'),'old blind manifests changed')
    else:
        need(receipt['role']=='SYNTHETIC_CUSTODY','real prior not permitted for synthetic fixture')
    key=load(ix)
    need(bool(re.fullmatch('[0-9a-f]{64}',key['private_id_namespace'])) and
         bool(re.fullmatch('[0-9a-f]{64}',key['truth_commitment'])),'invalid prior namespace')
    return bytes.fromhex(key['private_id_namespace']),old,key['truth_commitment']


def build(archive_paths,mapping_csv,lights_csv,destination,*,official=True,previous_blind_intake=None):
    """Build three input roles and a sibling custody vault. Custodian checks native defect-mask support; predictor never sees it.
    Must run only after source mapping reviewed and protocol/source freeze.
    Private destination must not be in repository or shared sync location.
    """
    need(set(archive_paths)==set(CLASSES),'exact approved two archives required')
    dst=Path(destination).resolve()
    vault=_vault(dst)
    need(not dst.exists() and not vault.exists() and not vault.is_symlink(),'new intake and separate custody vault only')
    need(not official or (mapping_csv is None and lights_csv is None),'R2 real admission requires publisher native masks')
    need(not official or previous_blind_intake is not None,'R4 requires the closed R3 blind input anchor')
    prior=_prior_blind_namespace(previous_blind_intake,dst,official) if previous_blind_intake is not None else None
    audits={c:audit_tar(archive_paths[c],c,official) for c in CLASSES}
    inventories={c:audits[c]['members'] for c in CLASSES}
    if mapping_csv is None and lights_csv is None:
        parsed={c:_native_metadata(archive_paths[c],inventories[c],c) for c in CLASSES}
        counts={c:parsed[c][3] for c in CLASSES}
        expected={'Train':{'normal':16,'defective':16},'Test':{'normal':19,'defective':19}}
        need(all(n==expected for n in counts.values()),'official custody-only split count mismatch: '+json.dumps(counts,sort_keys=True))
        mapped=[row for c in CLASSES for row in parsed[c][0]]
        lights={c:parsed[c][1] for c in CLASSES}
        provenance=dict(native_light_sha256={c:parsed[c][2] for c in CLASSES},
             mapping_schema='publisher-native', batch='unknown', azimuth='nominal; uncalibrated')
    else:
        need(mapping_csv is not None and lights_csv is not None,'mapping and calibration must accompany each other')
        counts=None  # optional reviewed synthetic mapping, never admitted for a real R2 run
        mapped=rows(mapping_csv,FIELDS)
        lights={c:calibrated_lamps(lights_csv) for c in CLASSES}
        provenance=dict(mapping_sha256=sha(mapping_csv),lights_sha256=sha(lights_csv),
                        mapping_schema='independently reviewed metadata')
    groups=validate_mapping(mapped,lights,inventories,official=official)
    dst.mkdir(parents=True)
    images=dst/'anonymous_inputs'; images.mkdir()
    custody=vault; custody.mkdir()
    inputs={k:[] for k in ('fit','cal','test')}
    private={}; test_bits={}; requests={c:{} for c in CLASSES}; ids={}; salt=prior[0] if prior else os.urandom(32)
    for ci,c in enumerate(CLASSES):
        train=sorted(oid for (cat,oid),g in groups.items() if cat==c and g[0]['official_split']=='train')
        test=sorted(oid for (cat,oid),g in groups.items() if cat==c and g[0]['official_split']=='test')
        rng=np.random.Generator(np.random.PCG64(np.random.SeedSequence([420251,ci])))
        ix=rng.permutation(len(train)); fit={train[i] for i in ix[:10]}
        for oid in train+test:
            g=sorted(groups[c,oid],key=lambda r:int(r['light_id']))
            role='test' if oid in test else ('fit' if oid in fit else 'cal')
            # opaque identity; source ordering and names removed from predictor input.
            ident=hmac.new(salt,('task025c|'+c+'|'+oid).encode(),hashlib.sha256).hexdigest()[:24]
            need(ident not in ids,'anonymous id collision')
            ids[ident]=(c,oid)
            f={}
            for row in g:
                l=str(row['light_id'])
                # neutral extension retained solely for image decoder
                path=images/ident/(l+Path(row['frame_member']).suffix.lower())
                requests[c][row['frame_member']]=path
                f[l]=str(path.relative_to(dst)).replace(os.sep,'/')
            inputs[role].append(dict(category=c,object_id=ident,view=0,frames=f))
            if role=='test':
                private[ident]=dict(category=c,mask_member=g[0]['mask_member'])
                test_bits[ident]=int(g[0]['defect'])
    hashes={}; same_item_lamps=set(); frame_digest={}
    for c in CLASSES:
        got=_unpack(archive_paths[c],requests[c],inventories[c],images)
        for src,h in got.items():
            path=requests[c][src]
            oid=path.parent.name
            # exact cross-physical duplicate content fails closed, all 12 lamps.
            other=hashes.setdefault(h['sha256'],oid)
            need(other==oid,'identical frame bytes across physical objects')
            need((oid,h['sha256']) not in same_item_lamps,'identical frame bytes across selected lights')
            same_item_lamps.add((oid,h['sha256']))
            h['path']=str(path.relative_to(dst)).replace(os.sep,'/')
            frame_digest[h['path']]=h['sha256']
        dump(custody/(c+'_frame_hashes.json'),got)
    for role,rs in inputs.items():
        for row in rs: row['frame_sha256']={l:frame_digest[p] for l,p in row['frames'].items()}
        dump(dst/('manifest_'+role+'.json'),sorted(rs,key=lambda r:r['object_id']))
    # Only the whole-cohort keyed commitment persists, never individual test bits.
    dump(custody/'index.json',dict(items=private,identity=ids,private_id_namespace=salt.hex(),
          archives={c:{k:v for k,v in audits[c].items() if k!='members'} for c in CLASSES},
          provenance=provenance,official=official,truth_commitment=_truth_commitment(salt,test_bits)))
    dump(dst/'custody_receipt.json',dict(role='R2_NATIVE_BLIND_CUSTODY' if official else 'SYNTHETIC_CUSTODY',
        counts=counts,index_sha256=sha(custody/'index.json'),mask_decoding='R3_AUTHOR_AUC_BOOLEAN_SUPPORT',
        label_source='nonzero native luminance of dedicated defect mask; no test image, score or prediction input'))
    # Only header metadata for test inputs; normal statistics use the inference decoder.
    from .extract import png_frame_header,source_gray
    files=[dst/rel for rs in inputs.values() for row in rs for rel in row['frames'].values()]
    modes=Counter(png_frame_header(f) for f in files)
    need(len(files)==1296 and set(modes)<= {'L','RGB'},'incomplete R4 source-frame header audit')
    if prior:
        current={k:sha(dst/('manifest_'+k+'.json')) for k in inputs}
        need(current==prior[1] and _truth_commitment(salt,test_bits)==prior[2],
             'R4 and previous custody manifests or whole-cohort commitments differ')
        dump(dst/'replay_receipt.json',dict(status='EXACT_BLIND_INPUT_REPLAY',manifest_roles=3,
             input_frames=len(files),file_hashes_in_manifests=True,whole_cohort_commitment_matches=True,
             source_modes=dict(sorted(modes.items())),prior_maps_or_fits_reused=False))
    summary=defaultdict(lambda:dict(total_frames=0,pixels=0,zeros=0,saturated=0))
    for role in ('fit','cal'):
        for obj in inputs[role]:
            for l,rel in obj['frames'].items():
                a=source_gray(dst/rel)
                d=summary[obj['category']+'_'+l]
                d['total_frames']+=1; d['pixels']+=int(a.size)
                d['zeros']+=int((a==0).sum());d['saturated']+=int((a==255).sum())
    dump(dst/'normal_intensity_audit.json',dict(rows=summary,registration='fixed-view as published; no test alignment fitting',batch='unknown'))
    return {r:len(xs) for r,xs in inputs.items()}

def unblind(destination, archive_paths, prediction_receipt, predictions_dir):
    """Open only test masks after exact per-item sealed prediction outputs verify.
    The receipt additionally binds manifests and config: the runner is responsible
    for verifying all frozen groups/methods and prior Git commit before invoking.
    prediction_receipt: {object_id: {relative prediction path: SHA256}}.
    """
    dst=Path(destination).resolve(); predroot=Path(predictions_dir).resolve()
    index=_vault(dst)/'index.json'
    need(sha(index)==load(dst/'custody_receipt.json')['index_sha256'],'custody commitment changed')
    p=load(index)
    if p['official']:
        from .run import verify_seal
        trusted=verify_seal(dst)
        need(not trusted['synthetic'] and trusted['items']==prediction_receipt and predroot==dst/'predictions',
             'full frozen real prediction seal required for custody release')
    test=load(dst/'manifest_test.json')
    ids={x['object_id'] for x in test}
    need(ids==set(p['items'])==set(prediction_receipt),'test seal incomplete')
    for ident,files in prediction_receipt.items():
        need(bool(files),'missing item seal')
        for rel,h in files.items():
            q=predroot/name_ok(rel)
            need(q.resolve().is_relative_to(predroot) and q.is_file() and not q.is_symlink()
                 and re.fullmatch('[a-f0-9]{64}',h) and sha(q)==h,'prediction seal failure')
    out=dst/'private_truth'/'unblinded'; need(not out.exists(),'unblind already exists')
    out.mkdir(parents=True)
    truth={}
    for c in CLASSES:
        audit=audit_tar(archive_paths[c],c,p['official'])
        need(audit['sha256']==p['archives'][c]['sha256'],'archive identity changed')
        req={}
        for ident,meta in p['items'].items():
            if meta['category']!=c: continue
            record={'category':c,'mask':None}
            if meta['mask_member']:
                q=out/(ident+Path(meta['mask_member']).suffix)
                req[meta['mask_member']]=q
                record['mask']=q.name
            truth[ident]=record
        _unpack(archive_paths[c],req,audit['members'],out)
    # Verify the source hand-label rather than silently thresholding an unknown mask.
    for ident,record in truth.items():
        a,native=mask_array(None if record['mask'] is None else out/record['mask'])
        record['defect']=int(native.any())
        record.update(native_positive=int(native.sum()),eval_positive=int(a.sum()),
                      disappeared=bool(native.any() and not a.any()))
    need(hmac.compare_digest(_truth_commitment(bytes.fromhex(p['private_id_namespace']),{k:r['defect'] for k,r in truth.items()}),
             p['truth_commitment']),'pretest custody versus post-seal truth disagreement')
    dump(out/'truth.json',truth)
    return out/'truth.json'

def mask_array(path):
    """Return (224x224 bool, native 512x512 bool), nearest neighbor of the original author's Boolean support."""
    from PIL import Image
    if path is None:
        native=np.zeros((512,512),dtype=bool)
    else:
        with Image.open(path) as im:
            native=_native_mask(im)
    a=np.asarray(Image.fromarray(native.astype(np.uint8)*255).resize((224,224),Image.Resampling.NEAREST))>0
    return a,native


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('stage',choices=['inventory','intake','unblind'])
    ap.add_argument('--gear',required=True,type=Path); ap.add_argument('--screw',required=True,type=Path)
    ap.add_argument('--mapping',type=Path); ap.add_argument('--lights',type=Path)
    ap.add_argument('--destination',type=Path,required=True); ap.add_argument('--prediction-receipt',type=Path)
    ap.add_argument('--previous-blind-intake',type=Path)
    ap.add_argument('--predictions-dir',type=Path)
    a=ap.parse_args(); paths={'gear':a.gear,'screw':a.screw}
    if a.stage=='inventory':
        results={c:audit_tar(p,c) for c,p in paths.items()}
        dump(a.destination,results)
    elif a.stage=='intake':
        need(bool(a.mapping)==bool(a.lights),'reviewed normalized mapping/light tables required together')
        print(build(paths,a.mapping,a.lights,a.destination,previous_blind_intake=a.previous_blind_intake))
    else:
        need(a.prediction_receipt and a.predictions_dir,'sealed predictions required')
        print(unblind(a.destination,paths,load(a.prediction_receipt),a.predictions_dir))

if __name__=='__main__': main()

