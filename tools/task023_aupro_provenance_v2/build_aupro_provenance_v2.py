from pathlib import Path
import hashlib, json, difflib, shutil, sys, re
def h(b):return hashlib.sha256(b).hexdigest()
src=Path(sys.argv[1]); dst=Path(sys.argv[2]); original=Path(sys.argv[3]); dst.mkdir(exist_ok=False)
raw=(src/'tools/task023/scoring.py').read_bytes()
assert h(raw)=='ab4d705c472dea6d2e2ba6dfaeb9544c80781b8e87868e8cf4bbae9d625a27b1'
old=b'5056d259e6fafea530a54b4b93e24ebbd89b36eab037e60c26dd9ad5bcd7f3d'; new=b'5056d259e6fafea530a54b24b93e24ebbd89b36eab037e60c26dd9ad5bcd7f3d'
assert len(old)==63 and len(new)==64 and raw.count(old)==1
p=raw.replace(old,new)
a=b'        for module,expected in ADEVAL_SOURCES.items():'
assert p.count(a)==1
p=p.replace(a,b'        if not all(len(v)==64 and all(c in "0123456789abcdef" for c in v) for v in (*ADEVAL_SOURCES.values(), *ADEVAL_HELPERS.values())):\n            raise ValueError("malformed pinned digest")\n'+a)
base=dst/'code-only';base.mkdir()
files={}
for sub in ('tools','vicad_syn','vicad_refinement'):
 for f in sorted((src/sub).rglob('*.py')):
  assert f.is_file() and not f.is_symlink()
  r=f.relative_to(src); d=base/r;d.parent.mkdir(parents=True,exist_ok=True)
  b=f.read_bytes(); d.write_bytes(p if r.as_posix()=='tools/task023/scoring.py' else b)
  files[r.as_posix()]=h(d.read_bytes())
(dst/'scoring_provenance_v2.py').write_bytes(p)
diff=''.join(difflib.unified_diff(raw.decode().splitlines(True),p.decode().splitlines(True),fromfile='frozen/scoring.py',tofile='external/scoring_provenance_v2.py'))
(dst/'scoring_provenance_v2.diff').write_text(diff,encoding='utf8')
(dst/'code-manifest.json').write_text(json.dumps(files,sort_keys=True,indent=2)+'\n')
s=original.read_bytes();assert h(s)=='7dd0f4de67e7c90d853daeec4792583fd7cb12edb4bcf2e9677a8dff77b5ef7f'
s=s.decode()
def rep(a,b):
 global s
 assert s.count(a)==1,a
 s=s.replace(a,b)
rep("dn=cfg['dino'];ps=cfg['psutil'];served={}","ps=cfg['psutil'];served={};assert cfg['kind']=='synthetic-only'")
rep(",dn,ps):",",ps):")
begin=s.index(" elif cfg['kind']=='custodian-attested-seen-once'")
end=s.index(" else:raise RuntimeError('no authorized payload selected')",begin)
s=s[:begin]+s[end:]
rep("bind(attempt/'intake.py','/intake.py',noexec=True)\nfor k in ('rgb_root','proof','weight','job'):bind(cfg[k],noexec=True)\nbind(cfg['state'],rw=True,noexec=True)","")
(dst/'synthetic_namespace_v2.py').write_text(s,encoding='utf8')
(dst/'derivation.json').write_text(json.dumps(dict(frozen_scoring_sha256=h(raw),derived_sha256=h(p),namespace_sha256=h(s.encode()),source_manifest_sha256=h((dst/'code-manifest.json').read_bytes()),corrected_expected_sha256=new.decode(),old_expected=old.decode(),code_only_files=len(files),actual_data_opened=False),sort_keys=True,indent=2)+'\n')
print((dst/'derivation.json').read_text())
