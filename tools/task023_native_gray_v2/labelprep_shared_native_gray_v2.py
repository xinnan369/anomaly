"""Trusted score-side label pack; never imported by the predictor.

No labels/masks are touched before tracked normal acceptance and complete sealed
prediction verification. Custodian must independently pin a *seen-eval-only*
authoritative inventory SHA (never a combined or generated-on-the-fly manifest).
Exact schema task023-label-source-v1: release, role, classes:{category:[
{id,label,frames:[12][10]{view_index,lamp,kind:'NoMask'} or
{view_index,lamp,kind:'mask',path,sha256,bytes,geometry:[1024,1024]}}]}.
Only the private pack contains labels, masks and opaque IDs. No public raw output.
"""
import argparse
import hashlib
import hmac
import io
import os
from pathlib import Path

import numpy as np
from PIL import Image

from tools.task023 import common, roles, score
from tools.task023.common import CL, CFG, digest, order_hash, require, safehex, save
from tools.task023.scoring import population
from native_shared_contract import NativeSharing

SOURCE_SCHEMA = 'task023-label-source-v1'
ROLE = 'seen-eval-scoring-only'
PROOF_SCHEMA = 'task023-label-preparation-v1'
SOURCE_SIZE = 1024
EVAL_SIZE = 224
VIEWS = 12
LAMPS = 10
NORMAL_PER_CLASS = 20
EXPECTED_POPULATION = dict(n=699,normal=200,abnormal=499,views=8388,
                           positive=88383,regions=5681,tiny=5645)


def _class_shape(cat):
    return score.class_shape(cat)


def _records(frames):
    require(type(frames) is list and len(frames)==VIEWS,'mask view count')
    for v,row in enumerate(frames):
        require(type(row) is list and len(row)==LAMPS,'mask lamp count')
        for l,rec in enumerate(row,1):
            require(type(rec) is dict and rec.get('kind') in ('NoMask','mask'),
                    'explicit mask/NoMask required')
            keys={'view_index','lamp','kind'}
            roles._keys(rec,keys | ({'path','sha256','bytes','geometry'} if rec['kind']=='mask' else set()))
            require(type(rec['view_index']) is int and rec['view_index']==v and
                    type(rec['lamp']) is int and rec['lamp']==l,'mask slot coordinates')
            if rec['kind']=='mask':
                roles._path_parts(rec['path'])
                require(safehex(rec['sha256']) and type(rec['bytes']) is int and
                        rec['bytes']>24 and rec['geometry']==[SOURCE_SIZE,SOURCE_SIZE],
                        'mask identity/geometry')
            yield rec


def _mask(root,rec):
    """Pinned PNG binary mask, explicit nearest-neighbor pixel-center sampling.

    We commit to PIL NEAREST (same pixel-center coordinates) 1024→224 on each
    lamp mask, then OR. There is intentionally no fallback interpolation,
    threshold search or post-failure alternate geometry.
    """
    if rec['kind']=='NoMask':
        return np.zeros((EVAL_SIZE,EVAL_SIZE),dtype=bool)
    raw=roles._read_file(roles._safe_file(root,roles._path_parts(rec['path'])))
    require(len(raw)==rec['bytes'] and digest(raw)==rec['sha256'],'mask identity mismatch')
    require(raw[:8]==roles.PNG_SIGNATURE,'mask must be PNG')
    with Image.open(io.BytesIO(raw)) as im:
        require(im.format=='PNG' and im.size==(SOURCE_SIZE,SOURCE_SIZE),'mask PNG geometry')
        require(getattr(im,'n_frames',1)==1 and im.mode in ('1','L','RGB','RGBA'),
                'mask image channel/frame format')
        a=np.asarray(im)
        native_gray_L8=(im.mode=='L' and a.dtype==np.uint8 and a.ndim==2 and a.shape==(1024,1024))
        if a.ndim==3:
            require(a.shape[-1] in (3,4) and np.array_equal(a[:,:,0],a[:,:,1]) and
                    np.array_equal(a[:,:,0],a[:,:,2]),'non-grayscale mask')
            if a.shape[-1]==4:
                require(np.all(a[:,:,3]==255),'mask alpha channel')
            a=a[:,:,0]
        require(a.shape==(SOURCE_SIZE,SOURCE_SIZE) and (native_gray_L8 or np.isin(a,[0,1,255]).all()),
                'mask is not binary')
        # Convert only the validated foreground/background values, not the
        # source RGB luminance. Explicit, integer-valued nearest resize.
        b=Image.fromarray(np.asarray(a!=0,dtype=np.uint8)*255)
        return np.asarray(b.resize((EVAL_SIZE,EVAL_SIZE),resample=Image.Resampling.NEAREST))!=0


def _bind_index(freeze,freeze_sha,index,index_sha):
    p=Path(os.path.abspath(os.fspath(freeze)))
    f=common.verify_normal_freeze(p,freeze_sha)
    dest=p.parent/'prediction'/'prediction-index.json'
    require(Path(os.path.abspath(os.fspath(index)))==dest,'prediction index not canonical')
    idx,_,_=score.prediction_inputs(dest,index_sha,freeze_sha,f)
    return p,f,idx


def prepare(freeze,freeze_sha,index,index_sha,source_root,source_manifest,
            source_manifest_sha,task_secret_path,out,sharing_manifest,sharing_manifest_sha):
    # Both gates happen before any label-side source/root/path/key read.
    p,f,idx=_bind_index(freeze,freeze_sha,index,index_sha)
    require(safehex(source_manifest_sha),'BLOCKED: no pinned seen-eval authority')
    output=roles._new_path(out)
    require(output==p.parent/'labels-pack','label pack outside fixed private namespace')
    root=roles._root(source_root)
    require(roles._outside(output,root),'source and label pack must be separate')
    manifest_path=Path(os.path.abspath(os.fspath(source_manifest)))
    key_path=Path(os.path.abspath(os.fspath(task_secret_path)))
    require(roles._outside(output,manifest_path) and roles._outside(output,key_path),
            'source manifest/key must not enter output')
    doc=roles._pinned_json(manifest_path,source_manifest_sha)
    roles._keys(doc,{'schema','role','release','classes'})
    require(doc['schema']==SOURCE_SCHEMA and doc['role']==ROLE and
            doc['release']==CFG['release'],'wrong label source authority')
    roles._keys(doc['classes'],CL)
    key=roles._read_file(key_path)
    require(len(key)==32,'private task key must be 32 bytes')
    sharing=NativeSharing(root,output,manifest_path,source_manifest_sha,sharing_manifest,sharing_manifest_sha,key_path)
    pseudonyms={}
    ys={}
    for c in CL:
        rows=doc['classes'][c]
        require(type(rows) is list and len(rows)==_class_shape(c)[0],'BLOCKED_MASK_SEMANTICS_MISMATCH: label specimen count')
        originals=[]
        opaque=[]
        y=[]
        for r in rows:
            roles._keys(r,{'id','label','frames'})
            x=r['id']
            require(isinstance(x,str) and x and not any(k in x for k in ('\r','\n','\x00')),
                    'invalid original ID')
            originals.append(x)
            opaque.append(hmac.new(key,('TASK-023\0'+c+'\0'+x).encode(),hashlib.sha256).hexdigest())
            require(type(r['label']) is int and r['label'] in (0,1),'specimen label is not binary')
            y.append(r['label'])
            sharing.consume(c,x,list(_records(r['frames'])))
        require(len(set(originals))==len(originals) and
                digest('\n'.join(originals).encode())==order_hash('seen-rgb',c),
                'historical ordered identity mismatch')
        require(opaque==idx['classes'][c]['ids'],'label/prediction identity mismatch')
        require(y.count(0)==NORMAL_PER_CLASS,'BLOCKED_MASK_SEMANTICS_MISMATCH: normal class count mismatch')
        pseudonyms[c]=opaque
        ys[c]=y

    sharing.finish()
    output.mkdir(mode=0o700)
    proof_path=output/'proof.json'
    proof={'schema':PROOF_SCHEMA,'status':'STARTED','freeze_sha256':freeze_sha,
           'prediction_index_sha256':index_sha,'producer_commit_sha':f['producer_commit_sha'],
           'source_manifest_sha256':source_manifest_sha,'task_key_commitment_sha256':digest(key),
           'source_geometry':[SOURCE_SIZE,SOURCE_SIZE],'eval_geometry':[EVAL_SIZE,EVAL_SIZE],
           'mask_resize':'nearest','nearest_backend':'Pillow.Image.Resampling.NEAREST',
           'fusion':'per-lamp resize then binary OR'}
    classes={}
    pops={}
    try:
        for c in CL:
            maskpath=output/(c+'.npy')
            a=np.lib.format.open_memmap(maskpath,mode='w+',dtype=np.bool_,shape=_class_shape(c))
            for i,r in enumerate(doc['classes'][c]):
                for v,row in enumerate(r['frames']):
                    fused=np.zeros((EVAL_SIZE,EVAL_SIZE),dtype=bool)
                    for rec in row:
                        fused |= _mask(root,rec)
                    a[i,v]=fused
            a.flush()
            try:
                pops[c]=population(a,np.asarray(ys[c]))
            except ValueError:
                proof['status']='BLOCKED_MASK_SEMANTICS_MISMATCH'
                raise
            del a
            maskpath.chmod(0o400)
            classes[c]={'ids':pseudonyms[c],'labels':ys[c],
                        'masks':{'path':maskpath.name,'sha256':common.sha(maskpath)}}
        totals={k:sum(r[k] for r in pops.values()) for k in EXPECTED_POPULATION}
        proof['population']=totals
        proof['expected_population']=EXPECTED_POPULATION
        if totals!=EXPECTED_POPULATION:
            proof['status']='BLOCKED_MASK_SEMANTICS_MISMATCH'
            save(proof_path,proof)
            proof_path.chmod(0o400)
            raise ValueError('mask semantics mismatch: frozen historical population')
        result={'schema':'task023-labels-v1','role':ROLE,
                'prediction_index_sha256':index_sha,'mask_resize':'nearest','classes':classes}
        manifest=output/'labels.json'
        save(manifest,result)
        manifest.chmod(0o400)
        proof['status']='PASS'
        proof['label_manifest_sha256']=common.sha(manifest)
        save(proof_path,proof)
        proof_path.chmod(0o400)
        output.chmod(0o500)
        return proof
    except BaseException:
        # Keep failed partial artifacts quarantined; no retry in same folder.
        if not proof_path.exists():
            if proof['status']=='STARTED':
                proof['status']='FAILED_RETAINED'
            save(proof_path,proof)
            proof_path.chmod(0o400)
        raise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ('freeze','freeze-sha256','index','index-sha256','source-root',
              'source-manifest','source-manifest-sha256','task-secret-path','out',
              'sharing-manifest','sharing-manifest-sha256'):
        parser.add_argument('--'+k,required=True)
    a=parser.parse_args()
    proof=prepare(a.freeze,a.freeze_sha256,a.index,a.index_sha256,a.source_root,
                  a.source_manifest,a.source_manifest_sha256,a.task_secret_path,a.out,
                  a.sharing_manifest,a.sharing_manifest_sha256)
    # Deidentified hash/status only. Do not log source paths or labels.
    print(proof['status'],proof['label_manifest_sha256'])


if __name__=='__main__':
    main()
