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

def native_fixture(p,cat,broken=False):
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
                    sample=('defect_' if d else '')+('%03d'%idx);idx+=1
                    stem=cat+'_'+sample
                    folder=split+'/'+sample+'/'
                    f=zero.copy();f[0,0]=idx;f[1,0]=1 if cat=='gear' else 2
                    addb(folder+stem+'_segmentation.png',b'foreground')
                    if d: addb(folder+stem+'_mask.png',dp)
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
    with pytest.raises(ValueError,match='nonbinary'): c.mask_array(p)
    rgb=np.stack([a,a,a],-1);rgb[0,0,1]=8;p.write_bytes(png(rgb))
    with pytest.raises(ValueError,match='non-gray'):frame_gray(p)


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
