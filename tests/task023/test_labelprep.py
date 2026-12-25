"""Generated PNG/NPY test suite; no repository datasets or gate releases."""
import hashlib
import hmac
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from tools.task023 import labelprep as lp, score, mechanism


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class TestLabelPack(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.base=Path(self.temp.name).resolve()
        self.root=self.base/'private'
        self.root.mkdir()
        self.source=self.base/'source'
        self.source.mkdir()
        self.manifest=self.base/'authority.json'
        self.freeze=self.root/'freeze.json'
        self.freeze_sha='b'*64
        self.producer='c'*40
        self.index=self.root/'prediction'/'prediction-index.json'
        self.index.parent.mkdir()
        self.out=self.root/'labels-pack'
        self.key=self.base/'key'
        self.key.write_bytes(bytes(range(32)))
        self.ids=['private-normal-1','private-abnormal-2']
        self.opaque=[hmac.new(self.key.read_bytes(),('TASK-023\0Bird\0'+x).encode(),
                              hashlib.sha256).hexdigest() for x in self.ids]
        self.shape=(2,2,2,2)
        self.expected=dict(n=2,normal=1,abnormal=1,views=4,positive=1,regions=1,tiny=1)
        self.doc={'schema':lp.SOURCE_SCHEMA,'role':lp.ROLE,'release':lp.CFG['release'],
                  'classes':{'Bird':[]}}
        for i,x in enumerate(self.ids):
            r={'id':x,'label':i,'frames':[]}
            for v in range(2):
                r['frames'].append([{'view_index':v,'lamp':l,'kind':'NoMask'}
                                    for l in (1,2)])
            self.doc['classes']['Bird'].append(r)
        path=self.source/'private-mask.png'
        a=np.zeros((4,4),np.uint8)
        a[1,1]=255 # pixel-center nearest 4->2, upper-left
        Image.fromarray(a).save(path)
        self.rec={'view_index':1,'lamp':2,'kind':'mask','path':path.name,'sha256':sha(path),
                  'bytes':path.stat().st_size,'geometry':[4,4]}
        self.doc['classes']['Bird'][1]['frames'][1][1]=self.rec
        cdir=self.index.parent/'Bird'
        cdir.mkdir()
        records={}
        for m in score.METHODS:
            p=cdir/(m+'.npy')
            np.save(p,np.zeros(self.shape,dtype=np.float32),allow_pickle=False)
            records[m]={'path':'Bird/'+p.name,'sha256':sha(p)}
        diag=[dict(i=i,j=j,**{x:0. for x in mechanism.FIELDS})
              for i in range(2) for j in range(2)]
        dp=cdir/'diagnostics.json'
        dp.write_text(json.dumps({"rows":diag}))
        dsha=sha(dp)
        seal={'producer_commit_sha':self.producer,'freeze_sha256':self.freeze_sha,
              'source_catalog_sha256':'d'*64,'diagnostics_sha256':dsha,
              'ids':self.opaque,'methods':records}
        sp=cdir/'class-seal.json'
        sp.write_text(json.dumps(seal))
        idx={'schema':'task023-predictions-v1','freeze_sha256':self.freeze_sha,
             'producer_commit_sha':self.producer,'source_catalog_sha256':'d'*64,
             'classes':{'Bird':{'ids':self.opaque,'methods':records}},
             'class_seals':{'Bird':{'path':'Bird/class-seal.json','sha256':sha(sp)}},
             'diagnostic_seals':{'Bird':{'path':'Bird/diagnostics.json','sha256':dsha}}}
        self.index.write_text(json.dumps(idx))
        self.index_sha=sha(self.index)
        config=[patch.object(lp,'CL',('Bird',)),patch.object(lp,'SOURCE_SIZE',4),
                patch.object(lp,'EVAL_SIZE',2),patch.object(lp,'VIEWS',2),
                patch.object(lp,'LAMPS',2),patch.object(lp,'NORMAL_PER_CLASS',1),
                patch.object(lp,'EXPECTED_POPULATION',self.expected),
                patch.object(lp,'_class_shape',lambda c:self.shape),
                patch.object(score,'CLASSES',('Bird',)),patch.object(score,'class_shape',lambda c:self.shape),
                patch.object(lp,'order_hash',lambda role,c:hashlib.sha256('\n'.join(self.ids).encode()).hexdigest()),
                patch.object(lp.common,'verify_normal_freeze',return_value={'producer_commit_sha':self.producer})]
        self.patches=config
        for p in config:p.start()
        self.addCleanup(self.cleanup)

    def cleanup(self):
        for p in reversed(self.patches):p.stop()
        self.temp.cleanup()

    def pin(self):
        self.manifest.write_text(json.dumps(self.doc))
        return sha(self.manifest)

    def prep(self,manifest_sha=None,root=None):
        if manifest_sha is None:
            manifest_sha=self.pin()
        return lp.prepare(self.freeze,self.freeze_sha,self.index,self.index_sha,
                          self.source if root is None else root,self.manifest,
                          manifest_sha,self.key,self.out)

    def test_roundtrip(self):
        proof=self.prep()
        self.assertEqual(proof['status'],'PASS')
        manifest=json.loads((self.out/'labels.json').read_text())
        self.assertEqual(manifest['schema'],'task023-labels-v1')
        self.assertEqual(manifest['classes']['Bird']['ids'],self.opaque)
        self.assertEqual(manifest['classes']['Bird']['labels'],[0,1])
        a=np.load(self.out/'Bird.npy',allow_pickle=False)
        self.assertTrue(a[1,1,0,0])
        self.assertEqual(a.sum(),1)
        for x in self.ids+['private-mask.png']:
            self.assertNotIn(x,(self.out/'labels.json').read_text())
            self.assertNotIn(x,(self.out/'proof.json').read_text())
        with self.assertRaisesRegex(ValueError,'create-once'):
            self.prep()

    def test_per_lamp_resize_then_binary_or(self):
        path=self.source/'second-mask.png'
        a=np.zeros((4,4),np.uint8)
        a[1,1]=255 # overlap first mask, must count once
        a[3,3]=255 # distinct foreground
        Image.fromarray(a).save(path)
        self.doc['classes']['Bird'][1]['frames'][1][0]={
            'view_index':1,'lamp':1,'kind':'mask','path':path.name,'sha256':sha(path),
            'bytes':path.stat().st_size,'geometry':[4,4]}
        self.expected['positive']=2
        proof=self.prep()
        self.assertEqual(proof['status'],'PASS')
        fused=np.load(self.out/'Bird.npy',allow_pickle=False)[1,1]
        np.testing.assert_array_equal(fused,np.eye(2,dtype=bool))

    def test_normal_freeze_failure_precedes_source(self):
        with patch.object(lp.common,'verify_normal_freeze',side_effect=ValueError('bad normal gate')):
            with self.assertRaisesRegex(ValueError,'bad normal gate'):
                self.prep(root=self.base/'missing')
        self.assertFalse(self.out.exists())

    def test_prediction_incomplete_precedes_source(self):
        (self.index.parent/'Bird'/('A.npy')).unlink()
        with self.assertRaisesRegex(ValueError,'file path invalid'):
            self.prep(root=self.base/'missing')
        self.assertFalse(self.out.exists())

    def test_wrong_lamp(self):
        self.rec['lamp']=1
        with self.assertRaisesRegex(ValueError,'mask slot coordinates'):
            self.prep()

    def test_unknown_gray_rejected(self):
        path=self.source/self.rec['path']
        a=np.zeros((4,4),np.uint8)
        a[1,1]=127
        Image.fromarray(a).save(path)
        self.rec.update(sha256=sha(path),bytes=path.stat().st_size)
        with self.assertRaisesRegex(ValueError,'not binary'):
            self.prep()
        self.assertFalse((self.out/'labels.json').exists())
        self.assertEqual(json.loads((self.out/'proof.json').read_text())['status'],'FAILED_RETAINED')

    def test_historical_population_blocks(self):
        self.expected['positive']=2
        with self.assertRaisesRegex(ValueError,'mask semantics mismatch'):
            self.prep()
        self.assertFalse((self.out/'labels.json').exists())
        self.assertEqual(json.loads((self.out/'proof.json').read_text())['status'],
                         'BLOCKED_MASK_SEMANTICS_MISMATCH')

    def test_path_escape(self):
        self.rec['path']='../outside.png'
        with self.assertRaisesRegex(ValueError,'path traversal'):
            self.prep()

    def test_pinned_authority(self):
        pinned=self.pin()
        self.rec['kind']='NoMask'
        self.pin()
        with self.assertRaisesRegex(ValueError,'pinned JSON digest'):
            self.prep(pinned)

    def test_wrong_original_ids(self):
        self.doc['classes']['Bird'][1]['id']='different'
        with self.assertRaisesRegex(ValueError,'historical ordered identity'):
            self.prep()

    def test_specimen_label_count(self):
        self.doc['classes']['Bird'][1]['label']=0
        with self.assertRaisesRegex(ValueError,'normal class count'):
            self.prep()


if __name__=='__main__':unittest.main()
