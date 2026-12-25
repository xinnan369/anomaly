"""Role isolation contract; only generated 1x1 PNG fixtures and mocked bindings."""
import hashlib
import json
import struct
import tempfile
import unittest
import zlib
from pathlib import Path
from unittest.mock import patch

from tools.task023 import roles


def hash_bytes(b):
    return hashlib.sha256(b).hexdigest()


def png(value):
    def chunk(t, data):
        return struct.pack('>I', len(data)) + t + data + struct.pack('>I', zlib.crc32(t+data))
    return (roles.PNG_SIGNATURE + chunk(b'IHDR', struct.pack('>IIBBBBB', 1, 1, 8, 2, 0, 0, 0)) +
            chunk(b'IDAT', zlib.compress(bytes([0, value, 0, 0]))) + chunk(b'IEND', b''))


class TestRolePreparation(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.base = Path(self.temp.name).resolve()
        self.source = self.base/'source'
        self.source.mkdir()
        self.manifest_path = self.base/'trusted-manifest.json'
        self.output = self.base/'private-fit'
        self.proof = self.base/'fit-proof.json'
        self.key = self.base/'task-key'
        self.key.write_bytes(bytes(range(32)))
        self.identity = 'ORIGINAL-RAW-IDENTITY-123'
        self.doc = {'schema':roles.SOURCE_SCHEMA, 'release':roles.CFG['release'],
                    'role':'fit', 'classes':{'Bird':[{'id':self.identity,'frames':[]}]}}
        for v in range(12):
            row = []
            for lamp in range(1,11):
                path = f'private-original-view-{v}-lamp-{lamp}.png'
                raw = png(v*10+lamp)
                (self.source/path).write_bytes(raw)
                row.append({'path':path,'view_index':v,'lamp':lamp,
                            'bytes':len(raw),'sha256':hash_bytes(raw)})
            self.doc['classes']['Bird'][0]['frames'].append(row)
        binding = {'ordered_original_ids_sha256':hash_bytes(self.identity.encode()),
                   'historical_archive_view_source_sha256':['a'*64]*12}
        self.patches = [
            patch.object(roles, 'CL', ('Bird',)),
            patch.object(roles, 'expected_count', lambda r,c:1),
            patch.object(roles, 'historical_binding', lambda r,c:binding),
            patch.object(roles, 'order_hash', lambda r,c:binding['ordered_original_ids_sha256'])
        ]
        for p in self.patches:
            p.start()
        self.addCleanup(self.cleanup)

    def cleanup(self):
        for p in reversed(self.patches):
            p.stop()
        roles._OPEN_CATALOGS.clear()
        self.temp.cleanup()

    def emit(self):
        self.manifest_path.write_text(json.dumps(self.doc), encoding='utf-8')
        return hash_bytes(self.manifest_path.read_bytes())

    def prepare(self, **kw):
        wanted = self.emit()
        return roles.prepare_role('fit', self.source, self.manifest_path, wanted,
                                  self.output, self.proof, task_secret_path=self.key, **kw)

    def first(self):
        return self.doc['classes']['Bird'][0]['frames'][0][0]

    def test_roundtrip_private_and_membership(self):
        proof = self.prepare()
        c = roles.open_catalog(self.output, 'fit', proof['catalog_sha256'])
        rec = c['Bird']['frames'][0][0][0]
        self.assertEqual(roles.rgb_bytes(self.output, rec), png(1))
        self.assertEqual(proof['slot_count'], 120)
        self.assertEqual(proof['distinct_rgb_blobs'],120)
        catalog_text = (self.output/'catalog.json').read_text()
        proof_text = self.proof.read_text()
        for forbidden in (self.identity,'private-original','path','ground_truth','label'):
            self.assertNotIn(forbidden, catalog_text)
            self.assertNotIn(forbidden, proof_text)
        self.assertTrue(roles.safehex(c['Bird']['ids'][0]))
        self.assertEqual(rec['opaque_id'], c['Bird']['ids'][0])
        self.assertEqual(rec['category'], 'Bird')
        forged = dict(rec, lamp=2)
        with self.assertRaisesRegex(ValueError,'slot absent'):
            roles.rgb_bytes(self.output, forged)
        with self.assertRaisesRegex(ValueError,'create-once'):
            self.prepare()

    def test_missing_lamp(self):
        self.doc['classes']['Bird'][0]['frames'][1].pop()
        with self.assertRaisesRegex(ValueError,'lamp count'):
            self.prepare()
        self.assertFalse(self.output.exists())

    def test_wrong_lamp(self):
        self.first()['lamp'] = 2
        with self.assertRaisesRegex(ValueError,'slot coordinate'):
            self.prepare()

    def test_duplicate_path(self):
        self.doc['classes']['Bird'][0]['frames'][0][1]['path'] = self.first()['path']
        with self.assertRaisesRegex(ValueError,'duplicate source'):
            self.prepare()

    def test_wrong_role(self):
        self.doc['role'] = 'development'
        with self.assertRaisesRegex(ValueError,'wrong schema/release/role'):
            self.prepare()

    def test_traversal(self):
        self.first()['path'] = '../untrusted.png'
        with self.assertRaisesRegex(ValueError,'traversal'):
            self.prepare()

    def test_wrong_original_order(self):
        self.doc['classes']['Bird'][0]['id'] = 'different-id'
        with self.assertRaisesRegex(ValueError,'original identity'):
            self.prepare()

    def test_wrong_source_bytes(self):
        (self.source/self.first()['path']).write_bytes(png(200))
        with self.assertRaisesRegex(ValueError,'RGB identity mismatch'):
            self.prepare()
        self.assertFalse(self.proof.exists())
        self.assertFalse((self.output/'catalog.json').exists())

    def test_pinned_authority_manifest(self):
        wanted = self.emit()
        self.first()['path'] = 'different.png'
        self.emit()
        with self.assertRaisesRegex(ValueError,'pinned JSON digest'):
            roles.prepare_role('fit',self.source,self.manifest_path,wanted,self.output,
                               self.proof,task_secret_path=self.key)
        self.assertFalse(self.output.exists())

    def test_source_symlink_rejected(self):
        path = self.source/self.first()['path']
        path.unlink()
        path.symlink_to(self.source/self.doc['classes']['Bird'][0]['frames'][0][1]['path'])
        with self.assertRaisesRegex(ValueError,'symbolic link'):
            self.prepare()

    def test_seen_requires_normal_acceptance_before_source_open(self):
        with self.assertRaisesRegex(ValueError,'no pinned normal acceptance'):
            roles.prepare_role('seen-rgb',self.base/'nonexistent',self.base/'missing',
                               None,self.output,self.proof,task_secret_path=self.key)

    def test_missing_authority_before_open(self):
        with self.assertRaisesRegex(ValueError, 'no pinned role-only'):
            roles.prepare_role('fit', self.base/'missing', self.base/'missing',
                               None, self.output, self.proof, task_secret_path=self.key)

    def test_seen_freeze_failure_stops_before_source_open(self):
        with patch.object(roles.common, 'verify_normal_freeze',
                          side_effect=ValueError('not a valid freeze'), create=True) as verify:
            with self.assertRaisesRegex(ValueError, 'not a valid freeze'):
                roles.prepare_role('seen-rgb',self.base/'nonexistent',self.base/'missing',
                                   'a'*64,self.output,self.proof,task_secret_path=self.key,
                                   normal_acceptance_path=self.base/'fake-freeze',
                                   normal_acceptance_sha256='b'*64)
            verify.assert_called_once_with(self.base/'fake-freeze','b'*64)

    def test_wrong_catalog_hash_and_role(self):
        proof = self.prepare()
        with self.assertRaisesRegex(ValueError,'pinned JSON'):
            roles.open_catalog(self.output,'fit','f'*64)
        with self.assertRaisesRegex(ValueError,'wrong schema/release/role'):
            roles.open_catalog(self.output,'development',proof['catalog_sha256'])

    def test_cross_role_overlap_detected(self):
        self.prepare()
        self.doc['role'] = 'development'
        wanted = self.emit()
        with self.assertRaisesRegex(ValueError,'opaque identity overlap'):
            roles.prepare_role('development',self.source,self.manifest_path,wanted,
                               self.base/'private-dev',self.base/'dev-proof.json',
                               task_secret_path=self.key)
        self.assertFalse((self.base/'dev-proof.json').exists())

    def test_closed_catalog_and_blob_symlink(self):
        proof = self.prepare()
        c = roles.open_catalog(self.output,'fit',proof['catalog_sha256'])
        rec = c['Bird']['frames'][0][0][0]
        roles._OPEN_CATALOGS.clear()
        with self.assertRaisesRegex(ValueError,'slot absent'):
            roles.rgb_bytes(self.output,rec)
        roles.open_catalog(self.output,'fit',proof['catalog_sha256'])
        p = self.output/'blobs'/(rec['sha256']+'.png')
        p.parent.chmod(0o700)  # deliberate adversarial modification
        p.unlink()
        p.symlink_to(self.source/self.first()['path'])
        with self.assertRaisesRegex(ValueError,'symbolic link'):
            roles.rgb_bytes(self.output,rec)


if __name__ == '__main__':
    unittest.main()
