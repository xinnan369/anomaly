"""Frozen paths, roles, immutable small files. No downloads or historical entry calls."""
import csv
import hashlib
import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / 'results/backbones_baselines'
CFG = json.loads((ART / 'protocol.json').read_text(encoding='utf-8'))
CL = tuple(CFG['classes'])
METHODS = tuple(CFG['methods'])
PHASES = tuple(CFG['phases'])


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(x):
    return hashlib.sha256(x).hexdigest()


def sha(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def safehex(x, n=64):
    return isinstance(x, str) and re.fullmatch('[a-f0-9]{%s}' % n, x) is not None


def load(path):
    def pairs(xs):
        require(len(xs) == len(dict(xs)), 'duplicate JSON key')
        return dict(xs)
    return json.loads(Path(path).read_text(encoding='utf-8'), object_pairs_hook=pairs)


def save(path, obj):
    with Path(path).open('x', encoding='utf-8', newline='\n') as f:
        json.dump(obj, f, sort_keys=True, indent=2, allow_nan=False)
        f.write('\n')


def inside(root, *parts, must_exist=True):
    root = Path(root)
    require(root.is_absolute() and not root.is_symlink() and root == root.resolve(),
            'root must be a canonical private directory')
    cur = root
    for part in parts:
        require(isinstance(part, str) and part not in ('', '.', '..') and
                '/' not in part and '\\' not in part and ':' not in part, 'path component')
        cur = cur / part
        require(not cur.is_symlink(), 'symbolic link disallowed')
    require(cur.resolve(strict=must_exist).is_relative_to(root), 'root mismatch')
    return cur


def git(*args):
    return subprocess.check_output(['git', *args], cwd=ROOT, text=True).strip()


def frozen_source():
    rec = load(ART / 'producer.json')
    require(git('rev-parse','HEAD:results/backbones_baselines/producer.json') ==
            git('hash-object',str(ART/'producer.json')), 'untracked producer receipt')
    p = rec['producer_commit_sha']
    require(safehex(p, 40) and git('rev-parse', p+'^') == CFG['parent'], 'not the pinned producer')
    require(git('branch', '--show-current') == CFG['branch'], 'wrong branch')
    contents=set(git('ls-tree','-r','--name-only',p,'--','tools/task023','tests/task023',
                     'instructions/TASK-023.md','results/backbones_baselines/protocol.json').splitlines())
    require(contents <= set(rec['sha256']) and len(contents)>=12,'missing producer binding')
    tree_ids=rec['historical_tree_ids']
    require(set(tree_ids)=={'tools/attribution','vicad_syn','vicad_refinement'},'historical source footprint')
    for folder,oid in tree_ids.items():
        require(oid==git('rev-parse',p+':'+folder) and oid==git('rev-parse','HEAD:'+folder) and
                not git('diff','--name-only',p,'--',folder) and
                not git('ls-files','--others','--exclude-standard','--',folder),
                'historical helper changed or shadowed')
    for rel, expected in rec['sha256'].items():
        require(sha(ROOT / rel) == expected and git('rev-parse', p+':'+rel) ==
                git('hash-object', str(ROOT / rel)), 'source bytes differ: '+rel)
    return p


def expected_count(role, cat):
    require(role in CFG['roles'] and cat in CL, 'role/class')
    return {'fit':18,'calibration':6,'development':5 if cat=='Dice' else 6,
            'seen-rgb':69 if cat=='Holder' else 70}[role]


def order_hash(role, cat):
    stage = 'test' if role == 'seen-rgb' else role
    with (ROOT / 'results/multi_illumination_residual' / (stage+'-binding.csv')).open() as f:
        rows = [r for r in csv.DictReader(f) if r['category'] == cat]
    require(len(rows) == 12 and len(set(r['ids'] for r in rows)) == 1, 'historical identity binding')
    return rows[0]['ids']


def historical_groups(cat, view):
    with (ROOT / 'results/multi_illumination_residual/assignments.csv').open() as f:
        rows = [r for r in csv.DictReader(f) if r['method']=='M234' and
                r['category']==cat and int(r['view_index'])==view]
    out={r['phase'].upper():tuple(map(int,r['lamps'].split())) for r in rows}
    require([len(out[p]) for p in PHASES[1:]] == [3,3,4] and
            sorted(sum([list(out[p]) for p in PHASES[1:]],[])) == list(range(1,11)),
            'historical M234 assignment')
    return out


def verify_normal_freeze(private_path, expected_sha):
    """Only a physically bound, version-controlled normal-only release unlocks seen inputs."""
    producer=frozen_source()
    anchor=ART/'normal-freeze.json'
    require(anchor.is_file() and git('rev-parse','HEAD:results/backbones_baselines/normal-freeze.json')==
            git('hash-object',str(anchor)),'no tracked normal-only acceptance receipt')
    rec=load(anchor)
    p=Path(private_path).absolute()
    require(p==p.resolve() and p.name=='freeze.json' and not p.is_symlink() and
            p.parent.name=='task023-s-reg4-seen-v1','canonical private experiment namespace')
    require(rec['release']==CFG['release'] and rec['producer_commit_sha']==producer and
            rec['verdict']=='PASS' and rec['freeze_sha256']==expected_sha==sha(p) and
            rec['private_state_root_sha256']==digest(str(p.parent).encode()),'normal freeze not released')
    f=load(p)
    require(f['normal_gates']==f['resource_probe']=='PASS' and f['producer_commit_sha']==producer and
            f['schema']=='task023-scoring-freeze-v1' and set(f['receipts'])=={'fit','cal','dev','probe'},
            'normal receipts')
    for k,item in f['receipts'].items():
        rel=Path(item['path'])
        require(not rel.is_absolute() and rel.as_posix()=={'fit':'fit/receipt.json',
                'cal':'calibration/receipt.json','dev':'development/receipt.json','probe':'probe/receipt.json'}[k],
                'normal receipt location')
        receipt=inside(p.parent,*rel.parts)
        require(sha(receipt)==item['sha256']==rec['receipt_sha256'][k],'normal receipt changed')
        rr=load(receipt)
        require(rr['verdict']=='PASS' and rr['producer_commit_sha']==producer,'normal gate failed')
    return f
