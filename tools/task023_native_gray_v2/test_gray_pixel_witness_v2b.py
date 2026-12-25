"""Only artificial prepared bool files and file-lock checks; no source data or score."""
from pathlib import Path
import tempfile,unittest,numpy as np,hashlib,os
from mask_semantics_audit_gray_v2b import sealed_regular,one_class
class TestWitness(unittest.TestCase):
 def test_raw_bool_hash_boundary_and_file_lock(self):
  with tempfile.TemporaryDirectory()as t:
   p=Path(t)/'mask.npy';x=np.zeros((2,12,224,224),bool);x[1,2,10:23,10:25]=1;x[1,2,50:64,50:64]=1
   np.save(p,x,allow_pickle=False);self.assertFalse(sealed_regular(p));p.chmod(0o400);self.assertTrue(sealed_regular(p))
   a=one_class(p,x.shape);self.assertEqual(a['mask_sha256'],hashlib.sha256(x.tobytes(order='C')).hexdigest());self.assertNotEqual(a['mask_sha256'],a['npy_file_sha256']);self.assertEqual((a['positive'],a['regions'],a['tiny']),(391,2,1))
   p.chmod(0o600);x[1,2,10,10]=0;np.save(p,x,allow_pickle=False);p.chmod(0o400);b=one_class(p,x.shape);self.assertNotEqual(a['mask_sha256'],b['mask_sha256']);self.assertEqual(b['positive'],390)
 def test_proof_and_label_manifest_locks(self):
  with tempfile.TemporaryDirectory()as t:
   root=Path(t);p=root/'proof.json';l=root/'labels.json'
   self.assertFalse(sealed_regular(p));p.write_bytes(b'{}');l.write_bytes(b'{}')
   self.assertFalse(sealed_regular(p));p.chmod(0o400);self.assertTrue(sealed_regular(p));self.assertFalse(sealed_regular(l));l.chmod(0o400);self.assertTrue(sealed_regular(l))
   alias=root/'fake-proof';alias.symlink_to(p);self.assertFalse(sealed_regular(alias));self.assertFalse(sealed_regular(root))
if __name__=='__main__':unittest.main(verbosity=2)
