"""Independent native-role admission binding, trusted outer operator/runtime only.
No mask decoding. A source path cannot be substituted for the exact independently staged readonly role.
"""
from pathlib import Path
import hashlib,json,stat
PINS=dict(native_ledger_sha256='b473a5856a862a8fecb365d7caed5f17f1cfbc3900bccd3d21a86119b3cb4e37',source_manifest_sha256='2a04100ac37b2259262253636863e0b231b9bfee3575bb25fd98b82b6347132c',sharing_manifest_sha256='595fcad0bb0ace056504b2780cb8687ad920a1221d646712a8cb667e613939d8',source_format_audit_sha256='47dbf16451467bae2d94d3b5b6abea0a5a5e8911b7b8ddafcb7c7ba67a5cb25e',n=5080,b=16969333)
def ck(ok,msg):
 if not ok:raise ValueError(msg)
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb')as f:
  for x in iter(lambda:f.read(4<<20),b''):h.update(x)
 return h.hexdigest()
def normal_path(p,dir=False):
 v=Path(p);ck(v.is_absolute() and v.resolve(strict=True)==v and not v.is_symlink(),'noncanonical role binding path')
 st=v.lstat();ck(stat.S_ISDIR(st.st_mode) if dir else stat.S_ISREG(st.st_mode),'wrong role binding file kind');return v
def read(p,expected):
 f=normal_path(p);ck(sha(f)==expected,'role receipt bytes changed')
 def unique(pairs):
  ck(len(pairs)==len(dict(pairs)),'duplicate JSON receipt key');return dict(pairs)
 return json.loads(f.read_bytes(),object_pairs_hook=unique)
def require_native_role(x,g,expected=PINS):
 # Only the operator and trusted runtime call this with the fixed default. Tests use separate mock commitments.
 root=normal_path(x['label_source'],dir=True)
 rootdig=hashlib.sha256(str(root).encode('utf-8')).hexdigest()
 ck(rootdig==g['role_root_sha256'] and not(root.stat().st_mode&0o222),'actual source must be exact independently staged canonical readonly root')
 for k in ('native_ledger_sha256','source_manifest_sha256','sharing_manifest_sha256','source_format_audit_sha256'):
  ck(g[k]==expected[k],'actual A/B/C/format authority pins changed')
 ck(sha(normal_path(x['label_manifest']))==expected['source_manifest_sha256'] and sha(normal_path(x['sharing_manifest']))==expected['sharing_manifest_sha256'],'actual source manifest/sidecar changed')
 ad=read(x['native_role_admission_receipt'],g['native_role_admission_sha256'])
 ck(ad['status']=='PASS_NATIVE_ROLE_ADMISSION_V2' and ad['role_root_sha256']==rootdig and ad['verified_native_files']==expected['n'] and ad['verified_native_bytes']==expected['b'] and ad['role_root_readonly'] is True and ad['formal_labelprep']==ad['formal_score']==0,'independent completed role root admission absent')
 for k in ('native_ledger_sha256','source_manifest_sha256','sharing_manifest_sha256','source_format_audit_sha256','staging_receipt_sha256','staging_terminal_sha256'):
  ck(ad[k]==g[k],'independent actual root admission binding changed')
 stage=read(x['native_role_staging_receipt'],g['staging_receipt_sha256']);term=read(x['native_role_staging_terminal'],g['staging_terminal_sha256'])
 ck(stage['schema']=='task023-native-role-staging-result-v2' and stage['scope']=='real' and stage['status']=='STAGED_PENDING_INDEPENDENT_REVIEW'
    and stage['files_limit']==stage['attempted_files']==stage['format_verified_files']==stage['sha_verified_files']==stage['materialized_files']==expected['n']
    and stage['logical_bytes_limit']==stage['bytes_read']==stage['materialized_bytes']==expected['b']
    and stage['copy_multiplicity']==1 and stage['role_root_readonly'] is True and stage['no_resize'] is True and stage['no_threshold_trial'] is True
    and stage['source_files_written']==stage['formal_labelprep']==stage['formal_score']==stage['generated_masks']==0
    and stage['failure_code'] is None and not stage['failed_partial_dirs_locked'],'original-byte role staging did not pass')
 ck(term['mode']=='real' and term['scope']=='real' and term['status']=='COMPLETE' and term['returncode']==0 and term['state_unchanged'] is True
    and term['receipt_sha256']==g['staging_receipt_sha256'] and term['claim_sha256']==stage['claim_sha256']
    and term['science_before_sha256']==term['science_after_sha256'] and term['science_before_sha256'] is not None,'staging terminal/scope failed')
 return rootdig
