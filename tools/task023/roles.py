"""Role-only RGB staging and predictor reader for TASK-023.

The preparer is NOT an inventory builder: its manifest must have been supplied by
a trusted custodian from an independently bound, *role-restricted* inventory.
A digest calculated from an arbitrary new manifest is not evidence of authority.
Without that inventory and its independently pinned SHA-256, staging is BLOCKED.
Never point this interface at mixed test metadata, masks or labels.

The private source manifest is task023-role-source-v1, with exact keys
schema, release, role, classes. Each class contains an ordered list of
{id, frames} specimens, frames being [12][10] nested records
{view_index,lamp,path,sha256,bytes}. Coordinates are view 0..11 and lamp 1..10;
path is a relative POSIX RGB filename in a source directory restricted to that
role. The manifest's authoritative path/coordinate/identity binding is required;
historical 013 source digests bind archives, not independently the original PNG.
Generated role catalogs and attestations never contain raw IDs or source paths.
"""
import csv
import hashlib
import hmac
import os
import stat
from pathlib import Path

from . import common
from .common import CFG, CL, digest, expected_count, load, order_hash, require, safehex, save

ROLE_SCHEMA = 'task023-role-catalog-v1'
SOURCE_SCHEMA = 'task023-role-source-v1'
PROOF_SCHEMA = 'task023-role-proof-v1'
ROLES = ('fit', 'calibration', 'development', 'seen-rgb')
PNG_SIGNATURE = b'\x89PNG\r\n\x1a\n'
SOURCE_RECORD = {'view_index', 'lamp', 'sha256', 'bytes'}
RECORD = SOURCE_RECORD | {'category', 'opaque_id'}
# Process-local membership index, derived only from hash-pinned catalogs. It is
# deliberately distinct from the caller's mutable returned dictionaries.
_OPEN_CATALOGS = {}


def _keys(x, keys):
    require(type(x) is dict and set(x) == set(keys), 'unexpected fields')


def _integer(x):
    return type(x) is int


def _root(path):
    # Reject symlinks in any component, including the root itself; accept
    # a relative root only by resolving its absolute lexical path.
    p = Path(os.path.abspath(os.fspath(path)))
    require(p == p.resolve(strict=True) and p.is_dir(), 'unsafe/private root missing')
    return p


def _safe_file(root, parts):
    p = common.inside(root, *parts)
    require(p.is_file() and not p.is_symlink(), 'not a private regular file')
    return p


def _read_file(p):
    require(type(p) is Path or isinstance(p, Path), 'path required')
    require(p == p.absolute() and p == p.resolve(strict=True), 'unsafe file path')
    flags = os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_BINARY', 0)
    fd = os.open(p, flags)
    with os.fdopen(fd, 'rb') as f:
        require(stat.S_ISREG(os.fstat(f.fileno()).st_mode), 'not a regular file')
        return f.read()


def _pinned_json(path, expected):
    require(safehex(expected), 'independent manifest/catalog SHA256 is required')
    p = Path(os.path.abspath(os.fspath(path)))
    raw = _read_file(p)
    require(digest(raw) == expected, 'pinned JSON digest mismatch')
    # Parse the exact verified bytes; reject duplicate keys and non-finite numbers.
    import json
    def pairs(xs):
        require(len(xs) == len(dict(xs)), 'duplicate JSON key')
        return dict(xs)
    def constant(_):
        raise ValueError('invalid JSON constant')
    return json.loads(raw.decode('utf-8'), object_pairs_hook=pairs, parse_constant=constant)


def _records(frames, source=False):
    require(type(frames) is list and len(frames) == 12, 'view count')
    for v, row in enumerate(frames):
        require(type(row) is list and len(row) == 10, 'lamp count')
        for l, rec in enumerate(row, 1):
            _keys(rec, SOURCE_RECORD | {'path'} if source else RECORD)
            require(_integer(rec['view_index']) and rec['view_index'] == v and
                    _integer(rec['lamp']) and rec['lamp'] == l, 'slot coordinate mismatch')
            require(safehex(rec['sha256']), 'RGB SHA256')
            require(_integer(rec['bytes']) and rec['bytes'] > 24, 'RGB byte count')
            if source:
                _path_parts(rec['path'])
            else:
                require(rec['category'] in CL and safehex(rec['opaque_id']),
                        'invalid slot identity')
            yield rec


def _path_parts(value):
    require(isinstance(value, str) and value.endswith('.png') and
            '\\' not in value and ':' not in value and '\x00' not in value,
            'source must be a relative PNG path')
    parts = value.split('/')
    require(all(x not in ('', '.', '..') for x in parts), 'source path traversal')
    return parts


def _verify_png(raw, rec):
    require(len(raw) == rec['bytes'] and digest(raw) == rec['sha256'], 'RGB identity mismatch')
    require(raw[:8] == PNG_SIGNATURE and raw[8:16] == b'\x00\x00\x00\x0dIHDR' and
            int.from_bytes(raw[16:20], 'big') > 0 and int.from_bytes(raw[20:24], 'big') > 0 and
            raw[-12:] == b'\x00\x00\x00\x00IEND\xaeB`\x82',
            'not PNG RGB input')
    return raw


def _check_role(doc, schema, role):
    require(role in ROLES, 'unknown role')
    _keys(doc, {'schema', 'release', 'role', 'classes'} |
          ({'source_manifest_sha256'} if schema == ROLE_SCHEMA else set()))
    require(doc['schema'] == schema and doc['release'] == CFG['release'] and
            doc['role'] == role, 'wrong schema/release/role')
    _keys(doc['classes'], CL)


def open_catalog(role_root, role, expected_hash):
    """Read only one catalog, never enumerate or open source or other roles."""
    root = _root(role_root)
    doc = _pinned_json(_safe_file(root, ['catalog.json']), expected_hash)
    _check_role(doc, ROLE_SCHEMA, role)
    require(safehex(doc['source_manifest_sha256']), 'missing trusted manifest binding')
    opaque = set()
    slots = set()
    for cat in CL:
        entry = doc['classes'][cat]
        _keys(entry, {'ids', 'frames'})
        n = expected_count(role, cat)
        require(type(entry['ids']) is list and type(entry['frames']) is list and
                len(entry['ids']) == len(entry['frames']) == n, 'role count mismatch')
        for i, frames in zip(entry['ids'], entry['frames']):
            require(safehex(i) and i not in opaque, 'opaque identity collision')
            opaque.add(i)
            for rec in _records(frames):
                require(rec['category'] == cat and rec['opaque_id'] == i,
                        'catalog slot class/identity mismatch')
                slots.add(_record_key(rec))
    for other_root, (other_role, other_hash, other_ids, _) in _OPEN_CATALOGS.items():
        if other_root != root and other_role != role:
            require(not (opaque & other_ids), 'opaque identity overlap in different roles')
    _OPEN_CATALOGS[root] = (role, expected_hash, frozenset(opaque), frozenset(slots))
    return doc['classes']


def _record_key(record):
    return tuple(record[k] for k in sorted(RECORD))


def rgb_bytes(role_root, record):
    """Open ONLY the content-addressed PNG selected by a validated record."""
    _keys(record, RECORD)
    require(safehex(record['sha256']) and _integer(record['bytes']) and
            record['bytes'] > 24 and _integer(record['view_index']) and
            0 <= record['view_index'] < 12 and _integer(record['lamp']) and
            1 <= record['lamp'] <= 10, 'invalid RGB record')
    root = _root(role_root)
    require(root in _OPEN_CATALOGS and _record_key(record) in _OPEN_CATALOGS[root][3],
            'slot absent from open hash-pinned catalog')
    path = _safe_file(root, ['blobs', record['sha256'] + '.png'])
    return _verify_png(_read_file(path), record)


def historical_binding(role, cat):
    stage = 'test' if role == 'seen-rgb' else role
    path = common.ROOT / 'results/multi_illumination_residual' / (stage+'-binding.csv')
    with path.open(newline='', encoding='utf-8') as f:
        rows = [r for r in csv.DictReader(f) if r['category'] == cat]
    require(len(rows) == 12 and sorted(int(r['view']) for r in rows) == list(range(12)),
            'historical view binding missing')
    want = order_hash(role, cat)
    require(all(r['ids'] == want and int(r['n']) == expected_count(role, cat)
                and safehex(r['source']) for r in rows), 'historical binding invalid')
    return {'ordered_original_ids_sha256': want,
            'historical_archive_view_source_sha256':
                [r['source'] for r in sorted(rows, key=lambda r: int(r['view']))]}


def _normal_gate(path, expected):
    # An independently pinned normal-acceptance certificate is prerequisite for
    # *preparation*, so even opening a seen-only manifest is forbidden beforehand.
    require(path is not None and safehex(expected), 'BLOCKED: no pinned normal acceptance')
    common.verify_normal_freeze(path, expected)
    return expected


def _new_path(path):
    path = Path(os.path.abspath(os.fspath(path)))
    parent = _root(path.parent)
    require(not path.exists() and not path.is_symlink() and path.parent == parent,
            'create-once path already exists or unsafe')
    return path


def _outside(a, b):
    return not a.is_relative_to(b) and not b.is_relative_to(a)


def prepare_role(role, source_root, source_manifest, expected_manifest_sha256,
                 role_root, proof_path, *, task_secret_path=None, normal_acceptance_sha256=None,
                 normal_acceptance_path=None):
    """Trusted offline staging only; never called by predictor.

    expected_manifest_sha256 must come from the custodian's separately frozen
    role-only authority. The digest and role evidence are mandatory; missing
    authoritative role-only inputs are a hard BLOCKED state. No fallback to a
    combined inventory. Interrupted preparations intentionally leave quarantined
    partial output, without a verified proof; never resume them in place.
    """
    require(role in ROLES, 'unknown role')
    gate = (_normal_gate(normal_acceptance_path, normal_acceptance_sha256)
            if role == 'seen-rgb' else None)
    require(safehex(expected_manifest_sha256), 'BLOCKED: no pinned role-only source manifest')
    root = _root(source_root)
    output, proof = _new_path(role_root), _new_path(proof_path)
    require(_outside(output, root) and _outside(output, proof) and
            _outside(proof, root), 'staging/proof/source must be separate')
    manifest_path = Path(os.path.abspath(os.fspath(source_manifest)))
    require(_outside(output, manifest_path) and _outside(proof, manifest_path),
            'manifest must not enter predictor output')
    require(task_secret_path is not None, 'BLOCKED: no private task-wide identity key')
    key_path = Path(os.path.abspath(os.fspath(task_secret_path)))
    require(_outside(output, key_path) and _outside(proof, key_path),
            'task key must not enter predictor output')
    key = _read_file(key_path)
    require(len(key) == 32, 'task key must be 32 random bytes')
    src = _pinned_json(manifest_path, expected_manifest_sha256)
    _check_role(src, SOURCE_SCHEMA, role)
    paths, raw_ids, bindings = set(), set(), {}
    # Validate all typed coordinates and original specimen ordering first.
    for cat in CL:
        specimens = src['classes'][cat]
        require(type(specimens) is list and len(specimens) == expected_count(role, cat),
                'role count mismatch')
        ids = []
        for specimen in specimens:
            _keys(specimen, {'id', 'frames'})
            identity = specimen['id']
            require(isinstance(identity, str) and identity and
                    not any(c in identity for c in ('\n', '\r', '\x00')) and
                    (cat, identity) not in raw_ids, 'bad/duplicate original identity')
            raw_ids.add((cat, identity))
            ids.append(identity)
            for rec in _records(specimen['frames'], source=True):
                require(rec['path'] not in paths, 'duplicate source slot path')
                paths.add(rec['path'])
        binding = historical_binding(role, cat)
        require(digest('\n'.join(ids).encode('utf-8')) ==
                binding['ordered_original_ids_sha256'] == order_hash(role, cat),
                'original identity order mismatch')
        bindings[cat] = binding

    # Private create-once output, no shared source paths/hard links or labels.
    output.mkdir(mode=0o700)
    blobs = output / 'blobs'
    blobs.mkdir(mode=0o700)
    result = {'schema': ROLE_SCHEMA, 'release': CFG['release'], 'role':role,
              'source_manifest_sha256':expected_manifest_sha256, 'classes':{}}
    seen = set()
    for cat in CL:
        entry = {'ids': [], 'frames': []}
        for specimen in src['classes'][cat]:
            identity = hmac.new(key, ('TASK-023\0'+cat+'\0'+specimen['id'])
                                .encode('utf-8'), hashlib.sha256).hexdigest()
            entry['ids'].append(identity)
            frames = []
            for row in specimen['frames']:
                target_row = []
                for rec in row:
                    raw = _verify_png(_read_file(_safe_file(root, _path_parts(rec['path']))), rec)
                    name = rec['sha256'] + '.png'
                    if name not in seen:
                        with (blobs/name).open('xb') as f:
                            f.write(raw)
                        (blobs/name).chmod(0o400)
                        seen.add(name)
                    target = {k:rec[k] for k in SOURCE_RECORD}
                    target.update(category=cat, opaque_id=identity)
                    target_row.append(target)
                frames.append(target_row)
            entry['frames'].append(frames)
        result['classes'][cat] = entry
    catalog = output / 'catalog.json'
    save(catalog, result)
    catalog.chmod(0o400)
    catalog_sha = common.sha(catalog)
    open_catalog(output, role, catalog_sha)
    blobs.chmod(0o500)
    output.chmod(0o500)
    attestation = {'schema':PROOF_SCHEMA, 'task':'TASK-023', 'release':CFG['release'],
                   'role':role, 'catalog_sha256':catalog_sha,
                   'authority_manifest_sha256':expected_manifest_sha256,
                   'task_key_commitment_sha256':digest(key),
                   'normal_acceptance_sha256':gate,
                   'historical_bindings':bindings,
                   'slot_count':sum(len(v['ids'])*120 for v in result['classes'].values()),
                   'distinct_rgb_blobs':len(seen),
                   'normal_role':role != 'seen-rgb',
                   'authority_basis':'independently pinned role-only source manifest supplied by custodian',
                   'historical_archive_digests_are_not_rgb_identity':True}
    save(proof, attestation)
    proof.chmod(0o400)
    return attestation
