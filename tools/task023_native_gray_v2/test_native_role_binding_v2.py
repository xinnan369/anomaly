"""Mock-only role-root binding negative tests. Does not use actual manifests, staging or claims."""
from pathlib import Path
import tempfile,hashlib,copy,json,os,unittest
import native_role_binding_v2 as R
import gray_role_runtime_v2b as Q
def H(s):return hashlib.sha256(s.encode()).hexdigest()
def put(p,o):p.write_text(json.dumps(o,sort_keys=True),encoding='utf-8');return R.sha(p)
class T(unittest.TestCase):
 def make(self,b):
  b.mkdir();r=b/'staged';r.mkdir();r.chmod(0o500);a=b/'source.json';a.write_bytes(b'toy source');s=b/'sharing.json';s.write_bytes(b'toy sharing')
  x=dict(label_source=str(r),label_manifest=str(a),sharing_manifest=str(s),native_role_admission_receipt=str(b/'admission.json'),native_role_staging_receipt=str(b/'staging.json'),native_role_staging_terminal=str(b/'term.json'))
  e=dict(native_ledger_sha256=H('toy ledger'),source_manifest_sha256=R.sha(a),sharing_manifest_sha256=R.sha(s),source_format_audit_sha256=H('toy format'),n=2,b=7)
  gate={k:v for k,v in e.items()if k not in ('n','b')};gate['role_root_sha256']=H(str(r))
  stage=dict(schema='task023-native-role-staging-result-v2',scope='real',status='STAGED_PENDING_INDEPENDENT_REVIEW',files_limit=2,attempted_files=2,format_verified_files=2,sha_verified_files=2,materialized_files=2,logical_bytes_limit=7,bytes_read=7,materialized_bytes=7,copy_multiplicity=1,role_root_readonly=True,no_resize=True,no_threshold_trial=True,source_files_written=0,formal_labelprep=0,formal_score=0,generated_masks=0,failure_code=None,failed_partial_dirs_locked=False,claim_sha256=H('mock-claim'))
  term=dict(mode='real',scope='real',status='COMPLETE',returncode=0,state_unchanged=True,claim_sha256=stage['claim_sha256'],science_before_sha256=H('same'),science_after_sha256=H('same'))
  adm=dict(status='PASS_NATIVE_ROLE_ADMISSION_V2',role_root_sha256=gate['role_root_sha256'],verified_native_files=2,verified_native_bytes=7,role_root_readonly=True,formal_labelprep=0,formal_score=0,**{k:v for k,v in e.items()if k not in ('n','b')})
  def pin():
   gate['staging_receipt_sha256']=put(Path(x['native_role_staging_receipt']),stage);term['receipt_sha256']=gate['staging_receipt_sha256']
   gate['staging_terminal_sha256']=put(Path(x['native_role_staging_terminal']),term)
   adm['staging_receipt_sha256']=gate['staging_receipt_sha256'];adm['staging_terminal_sha256']=gate['staging_terminal_sha256']
   gate['native_role_admission_sha256']=put(Path(x['native_role_admission_receipt']),adm)
  pin();return r,x,e,gate,stage,term,adm,pin
 def test_good_and_fixed_actual_refuses_toy(self):
  with tempfile.TemporaryDirectory()as t:
   r,x,e,g,s,z,a,pin=self.make(Path(t)/'fixture')
   self.assertEqual(R.require_native_role(x,g,e),g['role_root_sha256'])
   with self.assertRaises(ValueError):R.require_native_role(x,g)
   r.chmod(0o700)
 def test_role_substitution_alias_writable(self):
  with tempfile.TemporaryDirectory()as t:
   root=Path(t);r,x,e,g,s,z,a,pin=self.make(root/'fixture')
   another=root/'other';another.mkdir();another.chmod(0o500)
   with self.assertRaisesRegex(ValueError,'exact independently'):R.require_native_role(dict(x,label_source=str(another)),g,e)
   another.chmod(0o700);alias=root/'alias';alias.symlink_to(r,target_is_directory=True)
   with self.assertRaisesRegex(ValueError,'noncanonical'):R.require_native_role(dict(x,label_source=str(alias)),g,e)
   r.chmod(0o700)
   with self.assertRaisesRegex(ValueError,'readonly root'):R.require_native_role(x,g,e)
 def test_gate_manifest_wrong(self):
  with tempfile.TemporaryDirectory()as t:
   r,x,e,g,s,z,a,pin=self.make(Path(t)/'fixture');bad=dict(g,source_manifest_sha256=H('wrong'))
   with self.assertRaisesRegex(ValueError,'A/B/C/format'):R.require_native_role(x,bad,e)
   Path(x['sharing_manifest']).write_bytes(b'changed')
   with self.assertRaisesRegex(ValueError,'manifest/sidecar'):R.require_native_role(x,g,e)
   r.chmod(0o700)
 def test_staging_wrong_counts_and_mode(self):
  for fields in (dict(materialized_files=1),dict(copy_multiplicity=10),dict(no_resize=False),dict(scope='toy'),dict(formal_labelprep=1)):
   with self.subTest(fields=fields),tempfile.TemporaryDirectory()as t:
    r,x,e,g,s,z,a,pin=self.make(Path(t)/'fixture');s.update(fields);pin()
    with self.assertRaisesRegex(ValueError,'staging did not pass'):R.require_native_role(x,g,e)
    r.chmod(0o700)
 def test_terminal_wrong_status_or_state(self):
  for fields in (dict(returncode=1),dict(state_unchanged=False),dict(science_after_sha256=H('changed')),dict(mode='toy')):
   with self.subTest(fields=fields),tempfile.TemporaryDirectory()as t:
    r,x,e,g,s,z,a,pin=self.make(Path(t)/'fixture');z.update(fields);pin()
    with self.assertRaisesRegex(ValueError,'terminal/scope'):R.require_native_role(x,g,e)
    r.chmod(0o700)
 def test_bad_independent_admission(self):
  for fields in (dict(status='UNSIGNED'),dict(role_root_sha256=H('other')),dict(verified_native_bytes=8),dict(formal_score=1),dict(native_ledger_sha256=H('wrong'))):
   with self.subTest(fields=fields),tempfile.TemporaryDirectory()as t:
    r,x,e,g,s,z,a,pin=self.make(Path(t)/'fixture');a.update(fields);pin()
    with self.assertRaises(ValueError):R.require_native_role(x,g,e)
    r.chmod(0o700)
 def test_receipt_tamper_after_independent_pin(self):
  with tempfile.TemporaryDirectory()as t:
   r,x,e,g,s,z,a,pin=self.make(Path(t)/'fixture');Path(x['native_role_staging_receipt']).write_text('{}')
   with self.assertRaisesRegex(ValueError,'bytes changed'):R.require_native_role(x,g,e)
   r.chmod(0o700)
 def test_real_score_hard_disabled(self):
  with self.assertRaisesRegex(RuntimeError,'real score not authorized'):Q.real_admission(dict(owner_review=6504378725,delegated_review_comment=8058375155,role='score'))
if __name__=='__main__':unittest.main(verbosity=2)
