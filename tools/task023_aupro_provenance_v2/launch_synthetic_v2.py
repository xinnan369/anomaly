from pathlib import Path
import sys,os,json,hashlib,subprocess,shutil
base=Path(sys.argv[1]).resolve(strict=True);dest=Path(sys.argv[2]);mode=sys.argv[3]
python,python_base,psutil,proc_alias,thread_comm=sys.argv[4:9]
assert mode in ('static-only','cuda-fixture') and not dest.exists()
def h(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
rec=json.loads((base/'derivation.json').read_bytes());manifest=json.loads((base/'code-manifest.json').read_bytes())
assert h(base/'code-manifest.json')==rec['source_manifest_sha256']
assert all(h(base/'code-only'/r)==v for r,v in manifest.items())
assert set(f.relative_to(base/'code-only').as_posix() for f in (base/'code-only').rglob('*') if f.is_file())==set(manifest)
dest.mkdir(mode=0o700);(dest/'rootfs').mkdir(mode=0o700)
for src,name in [(base/'synthetic_namespace_v2.py','namespace.py'),(base/'synthetic_probe_v2.py','probe.py')]:shutil.copyfile(src,dest/name)
marker=dest/'mock-denied.txt';marker.write_text('mock marker only')
q=dict(kind='synthetic-only',source=str(base/'code-only'),python=python,python_base=python_base,psutil=psutil,helpers=dict(proc_alias=proc_alias,thread_comm=thread_comm))
(dest/'launcher.json').write_text(json.dumps(q,sort_keys=True))
(dest/'joint-input.json').write_text(json.dumps(dict(mode=mode,forbidden_marker=str(marker),derived_sha256=rec['derived_sha256']),sort_keys=True))
assert h(dest/'namespace.py')==rec['namespace_sha256']
# Trusted launcher establishes actual private PID proc first, then execs unchanged narrowed namespace.
cmd=['unshare','--user','--map-root-user','--mount','--net','--pid','--fork','--kill-child','--propagation','private','/usr/bin/python3','-B',str(base/'trusted_start_v2.py'),str(dest/'launcher.json')]
r=subprocess.run(cmd,cwd='/',stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.PIPE,close_fds=True,timeout=300)
(dest/'stdout.log').write_bytes(r.stdout);(dest/'stderr.log').write_bytes(r.stderr)
assert marker.read_text()=='mock marker only'
print(r.stdout.decode(errors='replace'),r.stderr.decode(errors='replace'),flush=True);sys.exit(r.returncode)
