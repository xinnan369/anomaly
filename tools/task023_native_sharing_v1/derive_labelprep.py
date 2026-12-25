"""Deterministically derive the review-authorized native-sharing label preparation entry.
Frozen source never written. Exit unless raw original bytes and each exact diff anchor match.
"""
from pathlib import Path
import hashlib,sys,ast,json,difflib
PIN='9382f9cda38e6d42882b052752efb87d0b3faf3e18edcdbd309e89d478025e12'
def h(b):return hashlib.sha256(b).hexdigest()
def derive(raw):
 if h(raw)!=PIN:raise ValueError('original frozen labelprep SHA differs')
 source=raw.decode('utf-8');s=source;changes=[]
 def one(name,a,b):
  nonlocal s
  if s.count(a)!=1:raise ValueError('nonunique frozen anchor '+name)
  s=s.replace(a,b);changes.append(name)
 one('external-absolute-imports','from . import common, roles, score\nfrom .common import CL, CFG, digest, order_hash, require, safehex, save\nfrom .scoring import population','from tools.task023 import common, roles, score\nfrom tools.task023.common import CL, CFG, digest, order_hash, require, safehex, save\nfrom tools.task023.scoring import population\nfrom native_shared_contract import NativeSharing')
 one('add-independently-pinned-sharing-sidecar','            source_manifest_sha,task_secret_path,out):','            source_manifest_sha,task_secret_path,out,sharing_manifest,sharing_manifest_sha):')
 one('init-native-reference-vetting','    paths=set()\n    pseudonyms={}','    sharing=NativeSharing(root,output,manifest_path,source_manifest_sha,sharing_manifest,sharing_manifest_sha,key_path)\n    pseudonyms={}')
 one('replace-global-path-rejection-with-only-declared-native-view','            for rec in _records(r[\'frames\']):\n                if rec[\'kind\']==\'mask\':\n                    require(rec[\'path\'] not in paths,\'duplicate source mask path\')\n                    paths.add(rec[\'path\'])','            sharing.consume(c,x,list(_records(r[\'frames\'])))')
 one('all-sharing-declarations-must-be-consumed','    output.mkdir(mode=0o700)','    sharing.finish()\n    output.mkdir(mode=0o700)')
 one('sidecar-cli-arguments',"'source-manifest','source-manifest-sha256','task-secret-path','out'):","'source-manifest','source-manifest-sha256','task-secret-path','out',\n              'sharing-manifest','sharing-manifest-sha256'):")
 one('pass-sidecar-cli','                  a.source_manifest,a.source_manifest_sha256,a.task_secret_path,a.out)','                  a.source_manifest,a.source_manifest_sha256,a.task_secret_path,a.out,\n                  a.sharing_manifest,a.sharing_manifest_sha256)')
 ast.parse(s)
 # The mask routine, slot validator and index gate are byte-exact; only the selected path-uniqueness blocks differ.
 for a,b in [('def _mask(', 'def _bind_index('),('def _records(', 'def _mask('),('def _bind_index(', 'def prepare('),("    output.mkdir(mode=0o700)","def main()")]:
  if source[source.index(a):source.index(b)]!=s[s.index(a):s.index(b)]:raise ValueError('frozen scientific block changed: '+a)
 return s.encode('utf-8'),changes
def main():
 orig,outdir=map(Path,sys.argv[1:]);raw=orig.read_bytes();result,changes=derive(raw)
 dst=outdir/'labelprep_shared_native_v1.py';diff=outdir/'labelprep_shared_native_v1.diff'
 patch=''.join(difflib.unified_diff(raw.decode().splitlines(keepends=True),result.decode().splitlines(keepends=True),fromfile='frozen/tools/task023/labelprep.py',tofile='external/labelprep_shared_native_v1.py'))
 with dst.open('xb')as f:f.write(result)
 with diff.open('xb')as f:f.write(patch.encode())
 record={'schema':'task023-labelprep-sharing-minimal-diff-v1','source_sha256':PIN,'derived_sha256':h(result),'diff_sha256':h(patch.encode()),'shared_contract_sha256':h((outdir/'native_shared_contract.py').read_bytes()),'whitelisted_transformations':changes,'original_slot_validator_pixel_resize_index_gate_and_output_body_byte_exact':True,'original_frozen_scoring_unchanged':True,'real_label_preparations':0}
 with (outdir/'derivation-receipt.json').open('x',encoding='utf-8',newline='\n')as f:json.dump(record,f,sort_keys=True,indent=2);f.write('\n')
 print('DERIVATION_PASS',record['derived_sha256'])
if __name__=='__main__':main()
