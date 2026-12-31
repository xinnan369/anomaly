"""Synthetic fixtures only. No real CSEM archives, source data or GPU."""
import io
from pathlib import Path
import tarfile
import gzip
import numpy as np
from PIL import Image
import pytest
from tools.task025c import custody as c
from tools.task025c.extract import frame_gray

def png(x):
    b=io.BytesIO();Image.fromarray(x).save(b,format='PNG');return b.getvalue()

def add(t,name,b):
    i=tarfile.TarInfo(name);i.size=len(b);t.addfile(i,io.BytesIO(b))

def native_fixture(p,cat,broken=False,imbalanced=False):
    with tarfile.open(p,'w:gz') as t:
        root=cat+'/'
        def addb(name,b):add(t,root+name,b)
        ang=np.arange(108)*np.pi/6
        v=np.c_[np.cos(ang),np.sin(ang),np.repeat(np.linspace(.9,.1,9),12)]
        addb('light_vectors.csv',b'x,y,z\n'+'\n'.join(','.join(str(x) for x in z) for z in v).encode())
        addb('light_intensities.csv',b'intensity\n'+('\n'.join(['127']*108)).encode())
        idx=1
        zero=np.zeros((512,512),np.uint8);defect=zero.copy();defect[100:120,100:120]=255
        zp=png(zero);dp=png(defect)
        for split,n in [('Train',16),('Test',19)]:
            for d in (False,True):
                for j in range(n):
                    sample=('defect_' if idx%3==0 else '')+('%03d'%idx);idx+=1  # spelling intentionally independent of mask truth
                    stem=cat+'_'+sample
                    folder=split+'/'+sample+'/'
                    f=zero.copy();f[0,0]=idx;f[1,0]=1 if cat=='gear' else 2
                    addb(folder+stem+'_segmentation.png',b'foreground')
                    if d or (imbalanced and split=='Train' and j==0): addb(folder+stem+'_mask.png',dp)
                    else: addb(folder+stem+'_mask.png',zp)
                    for e in range(1,10):
                        for a in range(1,13):
                            l=e*100+a
                            if broken and idx==2 and l==501:continue
                            # non-selected frames are metadata-only placeholders; selected have valid gray pixels
                            f[2,0]=a
                            addb(folder+stem+'_'+str(l)+'.png',png(f) if e==5 else b'not decoded')
        addb('Unannotated/unknown/unknown.png',b'not admitted')

def test_native_full(tmp_path):
    paths={x:tmp_path/(x+'.tar.gz') for x in c.CLASSES}
    for cat,p in paths.items():native_fixture(p,cat)
    out=tmp_path/'private'
    assert c.build(paths,None,None,out,official=False)=={'fit':20,'cal':12,'test':76}
    test=c.load(out/'manifest_test.json'); assert len(test)==76
    assert not (out/'private_truth').exists()
    vault=c._vault(out);assert vault.parent==out.parent and vault!=out
    receipt=c.load(out/'custody_receipt.json');index=c.load(vault/'index.json')
    assert receipt['index_sha256']==c.sha(vault/'index.json') and len(index['truth_commitment'])==64
    assert receipt['mask_decoding']=='R3_AUTHOR_AUC_BOOLEAN_SUPPORT'
    assert all(set(r)=={'category','mask_member'} for r in index['items'].values())
    assert receipt['counts']=={cat:{'Train':{'normal':16,'defective':16},'Test':{'normal':19,'defective':19}} for cat in c.CLASSES}
    assert all(set(c.load(out/('manifest_'+r+'.json'))[0])=={'category','object_id','view','frames','frame_sha256'} for r in ('fit','cal','test'))
    train=c.load(out/'manifest_fit.json')+c.load(out/'manifest_cal.json')
    # In this fixture physical IDs 1..16 are normal training and 17..32 anomalous;
    # the split must not use the independently mixed spelling or any test masks to choose fit.
    assert all(int(index['identity'][r['object_id']][1].split('_')[-1]) in range(1,17) for r in train)
    assert all(sum(r['category']==cat for r in c.load(out/'manifest_fit.json'))==10 for cat in c.CLASSES)
    clean=(vault/'index.json').read_bytes()
    (vault/'index.json').write_bytes(clean+b' ')
    with pytest.raises(ValueError,match='custody commitment changed'):
        c.unblind(out,paths,{},tmp_path)
    (vault/'index.json').write_bytes(clean)
    assert all(set(x)=={'category','object_id','view','frames','frame_sha256'} and set(map(int,x['frames']))==set(c.LAMPS) for x in test)
    assert all(all(c.sha(out/p)==x['frame_sha256'][l] for l,p in x['frames'].items()) for x in test)
    assert not (out/'private_truth'/'unblinded').exists()
    assert all(frame_gray(out/x['frames']['501']).shape==(3,448,448) for x in test[:2])
    with pytest.raises(ValueError,match='incomplete'):
        c.unblind(out,paths,{},tmp_path)
    pred=tmp_path/'pred'; pred.mkdir()
    receipt={}
    for x in test:
        ident=x['object_id']; name=ident+'.npy'
        path=pred/name;path.write_bytes(b'sealed synthetic signature only')
        receipt[ident]={name:c.sha(path)}
    truth=c.load(c.unblind(out,paths,receipt,pred))
    assert len(truth)==76 and sum(q['defect'] for q in truth.values())==38
    assert all(bool(v['native_positive'])==bool(v['defect']) for v in truth.values())

def test_bad_native_and_traversal(tmp_path):
    p=tmp_path/'gear.tar.gz'; native_fixture(p,'gear',broken=True)
    result=c.audit_tar(p,'gear',official=False)
    with pytest.raises(ValueError,match='108 unique'):
        c._native_metadata(p,result['members'],'gear')
    p2=tmp_path/'bad.tar.gz'
    with tarfile.open(p2,'w:gz') as t:add(t,'../file',b'bad')
    with pytest.raises(ValueError,match='unsafe'):c.audit_tar(p2,'gear',official=False)

def test_bad_mask_and_frame(tmp_path):
    p=tmp_path/'bad.png'; a=np.zeros((512,512),np.uint8);a[0,0]=7; p.write_bytes(png(a))
    _,native=c.mask_array(p); assert int(native.sum())==1 and native[0,0]
    rgb=np.stack([a,a,a],-1);rgb[0,0,1]=8;p.write_bytes(png(rgb))
    assert frame_gray(p).shape==(3,448,448)  # author prescribes Pillow L for RGB


def test_author_color_decode_matches_pillow_and_legacy_gray(tmp_path):
    from tools.task025c.extract import source_gray
    i,j=np.indices((512,512)); g=((17*i+19*j)%256).astype('uint8')
    rgb=np.stack((g,255-g,(g//3)),axis=-1);p=tmp_path/'test.png'
    def expected(v):
        a=np.asarray(Image.fromarray(v).convert('L'))
        b=np.array(Image.fromarray(np.repeat(a[...,None],3,axis=2),'RGB').resize((448,448),Image.Resampling.BILINEAR))
        return a,b.transpose(2,0,1)
    for v in (g,np.repeat(g[...,None],3,axis=2),rgb):
        p.write_bytes(png(v));a,b=expected(v)
        np.testing.assert_array_equal(source_gray(p),a);np.testing.assert_array_equal(frame_gray(p),b)
    # Source has no RGBA. Even though the author defines it, real inputs may not silently gain a new format.
    for alpha in (np.zeros_like(g),np.full_like(g,255),g):
        v=np.dstack((rgb,alpha));p.write_bytes(png(v))
        np.testing.assert_array_equal(source_gray(p,allow_rgba_fixture=True),expected(rgb)[0])
        with pytest.raises(ValueError,match='unsupported source PNG'):frame_gray(p)


@pytest.mark.parametrize('bad',('palette','LA','16bit-gray','16bit-RGB-header','size','crc','non-PNG'))
def test_source_frame_rejects_unverified_original_encoding(bad,tmp_path):
    import struct,zlib
    p=tmp_path/'fixture'; img=Image.new({'palette':'P','LA':'LA','16bit-gray':'I;16'}.get(bad,'L'),
                                      (512,511) if bad=='size' else (512,512))
    img.save(p,format='TIFF' if bad=='non-PNG' else 'PNG')
    if bad in ('16bit-RGB-header','crc'):
        d=bytearray(p.read_bytes())
        if bad=='16bit-RGB-header':
            d[24:26]=bytes((16,2));d[29:33]=struct.pack('>I',zlib.crc32(d[12:29]))
        else:d[29]^=1
        p.write_bytes(d)
    with pytest.raises(ValueError,match='wrong CSEM frame header|unsupported source PNG'):frame_gray(p)


def test_exact_sibling_custody_replay_and_refusal_after_unblind(tmp_path):
    paths={cat:tmp_path/(cat+'.tar.gz') for cat in c.CLASSES}
    for cat,p in paths.items():native_fixture(p,cat)
    old=tmp_path/'prior';new=tmp_path/'fresh'
    c.build(paths,None,None,old,official=False)
    (old/'predictions').mkdir()
    (old/'predictions'/'must-not-be-read.npz').write_bytes(b'not a prediction file; never opened')
    assert c.build(paths,None,None,new,official=False,previous_blind_intake=old)=={'fit':20,'cal':12,'test':76}
    for role in ('fit','cal','test'):
        fn='manifest_'+role+'.json';assert (old/fn).read_bytes()==(new/fn).read_bytes()
    a=c.load(new/'replay_receipt.json')
    assert a['input_frames']==1296 and a['whole_cohort_commitment_matches'] and a['file_hashes_in_manifests']
    assert a['source_modes']=={'L':1296} and not a['prior_maps_or_fits_reused']
    assert not (new/'predictions').exists() and not (new/'fit_cache').exists()
    assert c.load(c._vault(new)/'index.json')['truth_commitment']==c.load(c._vault(old)/'index.json')['truth_commitment']
    (old/'mask_seal.json').write_text('{}')
    with pytest.raises(ValueError,match='not eligible'):c._prior_blind_namespace(old,tmp_path/'another',False)
    (old/'mask_seal.json').unlink();idx=c._vault(old)/'index.json';idx.write_bytes(idx.read_bytes()+b' ')
    with pytest.raises(ValueError,match='binding invalid'):c._prior_blind_namespace(old,tmp_path/'another',False)


def test_exhaustive_native_luminance_and_nearest_commutation(tmp_path):
    # A 512-square synthetic mask contains every byte value, with each sampled in many locations.
    i,j=np.indices((512,512)); v=((17*i+31*j)%256).astype(np.uint8)
    assert np.array_equal(np.unique(v),np.arange(256)); p=tmp_path/'synthetic.png'
    reference=(v.astype(np.float32)/255.).astype(bool)
    expected_nn=np.asarray(Image.fromarray(v).resize((224,224),Image.Resampling.NEAREST)).astype(np.float32)
    expected_nn=(expected_nn/255.).astype(bool)
    for alpha in (None,np.zeros_like(v),np.full_like(v,255),255-v):
        p.write_bytes(png(v if alpha is None else np.stack((v,alpha),axis=-1)))
        resized,native=c.mask_array(p)
        np.testing.assert_array_equal(native,reference)
        np.testing.assert_array_equal(resized,expected_nn)
    for old in (reference,reference.astype(np.uint8),reference.astype(np.uint8)*255):
        p.write_bytes(png(old)); resized,native=c.mask_array(p)
        np.testing.assert_array_equal(native,reference)
        np.testing.assert_array_equal(resized,expected_nn)


@pytest.mark.parametrize('bad',('RGB','RGBA','P','I;16','wrong-size','not-png'))
def test_native_defect_mask_rejects_out_of_contract_encodings(bad,tmp_path):
    mode=bad if bad not in ('wrong-size','not-png') else 'L'
    img=Image.new(mode,(512,511) if bad=='wrong-size' else (512,512))
    p=tmp_path/'fixture';img.save(p,format='TIFF' if bad=='not-png' else 'PNG')
    with pytest.raises(ValueError,match='wrong native mask format/shape|unverified mask encoding'):
        c.mask_array(p)


def test_official_calibration_table_preserves_order_and_values():
    directions=np.arange(108*3,dtype=np.float64).reshape(108,3)/17.0
    powers=np.arange(108,dtype=np.float64)[:,None]
    for head,x in ((b'x,y,z',directions),(b'intensity',powers)):
        raw=io.BytesIO()
        np.savetxt(raw,x,delimiter=',',fmt='%.17g')
        expected=np.loadtxt(io.BytesIO(raw.getvalue()),delimiter=',',ndmin=2)
        for eol in (b'\n',b'\r\n'):
            actual=c._light_table(head+eol+raw.getvalue(),head)
            np.testing.assert_array_equal(actual,expected)
            np.testing.assert_array_equal(actual,x)

@pytest.mark.parametrize('data,header',[
    (b'z,y,x\n'+b'1,2,3\n'*108,b'x,y,z'),
    (b'1,2,3\n'*108,b'x,y,z'),
    (b'x,y,z\n'+b'1,2,3\n'*107,b'x,y,z'),
    (b'intensity\n'+b'1,2\n'*108,b'intensity'),
    (b'intensity\n'+b'1\n'*107+b'oops\n',b'intensity'),
])
def test_official_calibration_table_rejects_unknown_schema_or_bad_body(data,header):
    with pytest.raises(ValueError):
        c._light_table(data,header)

def test_native_mask_census_not_foreground_and_not_resized(tmp_path):
    # A single native-positive pixel at the border, and a black luminance/opaque-alpha normal.
    z=np.zeros((512,512),dtype=np.uint8);pos=z.copy();pos[0,0]=7
    alpha=np.full_like(z,255)
    p=tmp_path/'custody-fixture.tar.gz';targets={'positive_mask.png','zero_mask.png'}
    with tarfile.open(p,'w:gz') as t:
        add(t,'positive_mask.png',png(pos));add(t,'zero_mask.png',png(np.stack([z,alpha],axis=-1)))
        add(t,'zero_segmentation.png',png(alpha))
        add(t,'unrelated_501.png',b'not a PNG -- cannot be opened')
    assert c._custody_labels(p,targets)=={'positive_mask.png':True,'zero_mask.png':False}
    with pytest.raises(ValueError,match='not every requested'):
        c._custody_labels(p,targets|{'missing_mask.png'})

def test_whole_cohort_binding_detects_changed_label():
    a={'toy-one':0,'toy-two':1};b={'toy-two':1,'toy-one':0};s=b'example only'
    assert c._truth_commitment(s,a)==c._truth_commitment(s,b)
    assert c._truth_commitment(s,a)!=c._truth_commitment(s,{'toy-one':1,'toy-two':0})
    assert c._truth_commitment(b'different namespace',a)!=c._truth_commitment(s,a)

def test_real_predictor_refuses_ordinary_process(tmp_path,monkeypatch):
    from tools.task025c.isolated import assert_role
    monkeypatch.delenv('TASK025C_BLIND_NAMESPACE',raising=False)
    with pytest.raises(RuntimeError,match='blind launcher'):
        assert_role(tmp_path)

def test_wrong_native_cohort_stops_before_publishing_inputs(tmp_path):
    import json
    paths={cat:tmp_path/(cat+'.tar.gz') for cat in c.CLASSES}
    for cat,p in paths.items():native_fixture(p,cat,imbalanced=(cat=='gear'))
    w=tmp_path/'blind-work'
    with pytest.raises(ValueError,match='official custody-only split count mismatch') as err:
        c.build(paths,None,None,w,official=False)
    counts=json.loads(str(err.value).split(': ',1)[1])
    assert set(counts)==set(c.CLASSES)
    assert counts['gear']=={'Train':{'normal':15,'defective':17},'Test':{'normal':19,'defective':19}}
    assert counts['screw']=={'Train':{'normal':16,'defective':16},'Test':{'normal':19,'defective':19}}
    assert not w.exists() and not c._vault(w).exists()
