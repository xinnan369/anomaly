from pathlib import Path
import hashlib,json,os,sys,platform,importlib.metadata as md
import numpy as np, scipy, torch
sys.path.insert(0, os.getcwd())
from tools.task023 import scoring as s
p=Path('/joint-input.json'); q=json.loads(p.read_bytes())
def h(b):return hashlib.sha256(b).hexdigest()
assert q['mode'] in ['static-only','cuda-fixture']
assert h(Path(s.__file__).read_bytes())==q['derived_sha256']
assert os.statvfs('/').f_flag & os.ST_RDONLY
assert os.statvfs(str(Path(s.__file__).parent)).f_flag & os.ST_RDONLY
assert not Path(q['forbidden_marker']).exists()
try: Path(q['forbidden_marker']).read_bytes()
except FileNotFoundError: pass
else: raise AssertionError('mock marker unexpectedly readable')
try: Path('/new-output').write_bytes(b'not permitted')
except OSError: pass
else: raise AssertionError('root write allowed')
runtime=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,torch=str(torch.__version__),cuda=torch.version.cuda,adeval=md.version('adeval'))
assert runtime==s.ADEVAL_RUNTIME
d=md.distribution('adeval')
official={k:h(d.locate_file(k.replace('.','/')+'.py').read_bytes()) for k in s.ADEVAL_SOURCES}
helpers={k:h((Path(s.__file__).resolve().parents[1]/'attribution'/k).read_bytes().replace(b'\r\n',b'\n'))for k in s.ADEVAL_HELPERS}
assert official==s.ADEVAL_SOURCES and helpers==s.ADEVAL_HELPERS and all(len(x)==64 for x in [*official.values(),*helpers.values()])
out=dict(status='PASS_STATIC',runtime=runtime,official=official,helpers=helpers,mock_marker_denied=True,root_write_denied=True,actual_data_opened=False,scoring_started=False)
if q['mode']=='cuda-fixture':
 out['fixture']=s.verify_adeval();out['status']=out['fixture']['status']
print(json.dumps(out,sort_keys=True),flush=True)
sys.exit(0 if out['status'] in ('PASS','PASS_STATIC') else 9)
