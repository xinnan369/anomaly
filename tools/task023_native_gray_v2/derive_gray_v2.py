"""Exact minimal original mode-L native grayscale admission, derived from already accepted shared-v1.
Only two text anchors; frozen producer, sharing contract, non-L behavior, binarization, resize and output proof unchanged.
"""
from pathlib import Path
import hashlib,json,ast,sys,difflib
V1='70215cb0e795885cebf0f0852cb682e6bcba7a7fae523ec900b0b171184c2aa1'
ORIGINAL='9382f9cda38e6d42882b052752efb87d0b3faf3e18edcdbd309e89d478025e12'
SHARING='43046ec74dd38a970987db9833887145435bf110d98775ff9918dfc25e2b90c8'
def h(b):return hashlib.sha256(b).hexdigest()
def transform(b):
 if h(b)!=V1:raise ValueError('unaccepted v1 sharing source')
 before=b.decode('utf-8');s=before
 changes=[
  ('exact-native-L-unsigned-8-bit-2D-1024-only','        a=np.asarray(im)\n        if a.ndim==3:', '        a=np.asarray(im)\n        native_gray_L8=(im.mode==\'L\' and a.dtype==np.uint8 and a.ndim==2 and a.shape==(1024,1024))\n        if a.ndim==3:'),
  ('retain-old-discrete-guard-for-every-other-mode', '        require(a.shape==(SOURCE_SIZE,SOURCE_SIZE) and np.isin(a,[0,1,255]).all(),', '        require(a.shape==(SOURCE_SIZE,SOURCE_SIZE) and (native_gray_L8 or np.isin(a,[0,1,255]).all()),')
 ]
 for name,x,y in changes:
  if s.count(x)!=1:raise ValueError('nonunique locked anchor '+name)
  s=s.replace(x,y)
 ast.parse(s)
 # Every function outside the original mask body has identical source bytes.
 a=before.index('def _mask(');z=before.index('def _bind_index(')
 if s[:s.index('def _mask(')]!=before[:a] or s[s.index('def _bind_index('):]!=before[z:]:raise ValueError('non-mask code changed')
 if before[before.index('        b=Image.fromarray'):z] != s[s.index('        b=Image.fromarray'):s.index('def _bind_index(')]:raise ValueError('binarization/resize changed')
 return s.encode('utf-8'),[x[0]for x in changes]
def main():
 old,original,sharing,output=map(Path,sys.argv[1:]);v1=old.read_bytes()
 assert h(original.read_bytes())==ORIGINAL and h(sharing.read_bytes())==SHARING
 derived,white=transform(v1)
 delta=''.join(difflib.unified_diff(v1.decode().splitlines(keepends=True),derived.decode().splitlines(keepends=True),fromfile='accepted-v1/labelprep_shared_native_v1.py',tofile='v2/labelprep_shared_native_gray_v2.py')).encode()
 for fn,raw in [('labelprep_shared_native_gray_v2.py',derived),('labelprep_gray_v2.diff',delta),('native_shared_contract.py',sharing.read_bytes())]:
  with (output/fn).open('xb')as f:f.write(raw)
 with (output/'gray-derivation-receipt.json').open('x',encoding='utf-8',newline='\n')as f:
  json.dump(dict(schema='task023-native-gray-minimal-derivation-v2',owner_delegated_review_comment=8058375155,frozen_producer='37173f5525f5bb9803bf1966cf1b1c9630539337',original_labelprep_sha256=ORIGINAL,accepted_shared_v1_sha256=V1,shared_contract_unchanged_sha256=SHARING,derived_sha256=h(derived),diff_sha256=h(delta),whitelisted_changes=white,all_other_functions_byte_exact=True,original_a_ne_zero_and_Pillow_NEAREST_byte_exact=True,real_labelprep_attempts=0,real_scores=0),f,sort_keys=True,indent=2);f.write('\n')
 print('GRAY_DERIVATION_PASS',h(derived),flush=True)
if __name__=='__main__':main()
