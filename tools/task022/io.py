"""Offline I/O, exact identities, durable seals. No label/mask reader in this module."""
import hashlib, json, os, re, subprocess
from pathlib import Path
from .design import CLASSES, require
ROOT=Path(__file__).resolve().parents[2]
RESULT=ROOT/"results/eyecandies_transfer"
BASE="b8913c5bb90ddf9ed7316e0b21284f7ec98eebe9"
BRANCH="research/task-022-eyecandies"
PROTECTED=("tools/task022","tools/attribution","tools/comprehensive","vicad_syn",
           "tests","instructions/TASK-022.md","results/eyecandies_transfer/config.json",
           "instructions/TASK-022-FORMAL-AUTHORIZATION.md")
REVISION_PARENT="8e4207d47e4d1c858cb97e8d421c8bc91f9b01d0"
REVISION_FILES={"tools/task022/io.py","tools/task022/statistics.py","tools/task022/predict.py","tools/task022/score.py","tools/task022/custody.py","tools/task022/formal_handoff.py","tools/task022/formal_normal_root.py","tools/task022/stage_public.py","tests/task022/test_formal_revision.py","instructions/TASK-022-FORMAL-AUTHORIZATION.md"}
def sha(p):
    h=hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""): h.update(b)
    return h.hexdigest()
def digest(o):
    return hashlib.sha256(json.dumps(o,separators=(",",":"),sort_keys=True,allow_nan=False).encode()).hexdigest()
def write(p,o):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open("x",encoding="utf-8",newline="\n") as f:
        json.dump(o,f,indent=2,sort_keys=True,ensure_ascii=False,allow_nan=False);f.write("\n")
        f.flush();os.fsync(f.fileno())
def read(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))
def git(*a,cwd=ROOT):
    return subprocess.check_output(["git","-C",str(cwd),*a],text=True).strip()
def frozen():
    cfg=read(RESULT/"freeze.json"); tag=cfg["protocol_commit"]
    require(re.fullmatch(r"[a-f0-9]{40}",tag) and git("branch","--show-current")==BRANCH,"branch")
    git("merge-base","--is-ancestor",tag,"HEAD")
    require(git("rev-parse",tag+"^")==BASE and not git("status","--porcelain"),"freeze/dirty worktree")
    rev=cfg.get("approved_revision_commit")
    if rev is None:
        require(not git("diff","--name-only",tag,"HEAD","--",*PROTECTED),"protocol drift")
        return tag
    require(re.fullmatch(r"[a-f0-9]{40}",rev) and cfg.get("revision_parent")==REVISION_PARENT
            and git("rev-parse",rev+"^")==REVISION_PARENT,"invalid approved revision parent")
    git("merge-base","--is-ancestor",tag,rev);git("merge-base","--is-ancestor",rev,"HEAD")
    require(set(git("diff","--name-only",tag,rev,"--",*PROTECTED).splitlines())==REVISION_FILES,"unapproved revision scope")
    require(not git("diff","--name-only",rev,"HEAD","--",*PROTECTED),"revised protected protocol drift")
    return rev
def below(root,*pieces):
    root=Path(root).resolve(strict=True)
    p=root
    for s in pieces:
        require(isinstance(s,str) and re.fullmatch(r"[A-Za-z0-9_.-]+",s) and s not in (".",".."),"unsafe member")
        p=p/s
        require(not p.is_symlink() and (not hasattr(p,"is_junction") or not p.is_junction()),"linked archive member")
    require(p.resolve(strict=True).is_relative_to(root),"path left dataset root")
    return p
def rawdir(root,c,role):
    require(c in CLASSES and role in ("train","val","test_public"),"forbidden class or role")
    return below(root,c,role,"data")
def members(root,c,role):
    """Enumerate only names matching the RGB allowlist. No auxiliary/member metadata opened."""
    folder=rawdir(root,c,role); byid={}
    for i in range(6):
        for p in folder.glob(f"*_image_{i}.png"):
            m=re.fullmatch(r"([0-9]+)_image_([0-5])\.png",p.name)
            require(m is not None,"unrecognized RGB identity")
            sid=m[1]; item=byid.setdefault(int(sid),[sid,set()])
            require(sid==item[0] and i not in item[1],"duplicate canonical ID")
            item[1].add(i)
    require(len(byid)==dict(train=1000,val=100,test_public=50)[role],"incomplete official cohort")
    require(all(v[1]==set(range(6)) for v in byid.values()),"incomplete six-light sample")
    return {i:v[0] for i,v in sorted(byid.items())}
def rgb(root,c,role,sid):
    require(isinstance(sid,str) and re.fullmatch(r"[0-9]+",sid),"bad RGB identity")
    return [below(rawdir(root,c,role),f"{sid}_image_{i}.png") for i in range(6)]
def verified_bytes(path,h):
    data=Path(path).read_bytes()
    require(hashlib.sha256(data).hexdigest()==h,"RGB changed or reordered after manifest")
    return data
def images_digest(root,c,role,sid):
    return [sha(p) for p in rgb(root,c,role,sid)]
def add_identity(registry, hashes):
    # Detect a copied specimen even if the six filenames or order changed.
    require(len(hashes)==6,"six SHA-256 values required")
    key=digest(sorted(hashes)); require(key not in registry,"duplicate image-set identity across roles or objects")
    registry.add(key); return key
def release(binding):
    d=read(binding)
    require(d["dataset"]=="Eyecandies" and isinstance(d["version"],str) and d["version"] and d["rights_record"]
            and d["integrity_record"] and set(d["archives"])==set(CLASSES),"release not verified")
    for v in d["archives"].values():
        require(re.fullmatch("[a-f0-9]{64}",v["sha256"]) and v["size_bytes"]>0
                and v["source"] and v["extraction_verified"] is True,"unverified archive")
    require(d["public_test_exposure"] in ("none_known","unknown","known"),"audit prior exposure")
    return d
def workspace(root,state):
    root=Path(root).resolve(strict=True); state=Path(state).resolve()
    for a,b in ((root,state),(root,ROOT),(state,ROOT)):
        require(not(a.is_relative_to(b) or b.is_relative_to(a)),"non-isolated assets or output")
    return root,state
def state_id(state):
    return digest(os.path.normcase(str(state.resolve())))
def normal_guard(state,code):
    receipt=read(RESULT/"normal-freeze.json")
    require(receipt["protocol_commit"]==code and receipt["state_id"]==state_id(state)
            and sha(state/"normal.json")==receipt["normal_sha256"],"normal seal missing or changed")
    return read(state/"normal.json"),receipt
def healthy(state,normal):
    for name,h in normal["artifacts"].items():
        require(sha(below(state,*Path(name).parts))==h,"fit/calibration/development evidence changed")
def marked(p, data):
    # Exclusive durable marker precedes any test payload read. A failed stage is never retried.
    write(p,data)
