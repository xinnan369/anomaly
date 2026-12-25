"""TASK-023A independent, custody-only identity witness. Prints commitments, never rows.
Real entry has four compiled-in pins and four read-only mount points; reads no image, prediction maps or direct raw root. Use exclusively within admitted custody claim.
"""
import csv, hashlib, hmac, io, json, os, re, stat, sys
from pathlib import Path,PurePosixPath
CL=("Bird","Car","Cube","Dice","Doll","Holder","Motor","Ring","Teapot","Tube")
REL="05abc5d03167354a7ef98541236b5c0bd00abadf"
SHAS={"source.json":"2a04100ac37b2259262253636863e0b231b9bfee3575bb25fd98b82b6347132c","index.json":"2a5d5777d487b8e045c3ab55cfed50a2aa4358709173829ae53ad0c0e8b778d1","order.csv":"5f507dd916928c7588058006b6001385dd7af519d08ba205d6ddd03bb1e42723","secret.bin":"fcec3c84455be6069c1868241356f87ce6cb2d0e060f7bd9c224d3761559bff8"}
def sha(v):return hashlib.sha256(v).hexdigest()
def chk(ok,code):
    if not ok:raise ValueError(code)
def hx(x):return type(x) is str and re.fullmatch(r"[a-f0-9]{64}",x) is not None
def pairs(xs):
    chk(len(xs)==len(dict(xs)),"duplicate json key");return dict(xs)
def parse(b):return json.loads(b,object_pairs_hook=pairs)
def commitment(opaque,labels):
    h=hashlib.sha256()
    for s,y in zip(opaque,labels,strict=True):h.update(bytes.fromhex(s));h.update(bytes([y]))
    return h.hexdigest()
def rows_witness(doc,idx,data,key,classes,n_expected,normal,views,lamps,expected_amount=None):
    chk(set(doc)=={"schema","release","role","classes"} and doc["schema"]=="task023-label-source-v1" and doc["role"]=="seen-eval-scoring-only" and doc["release"]==REL,"source provenance")
    chk(idx["schema"]=="task023-predictions-v1" and set(idx["classes"])==set(doc["classes"])==set(classes),"class index")
    chk(len(key)==32,"secret length")
    tab=csv.DictReader(io.StringIO(data.decode("utf-8-sig"),newline=""));fields=["category","view","n","error","ids","source"]
    chk(tab.fieldnames==fields,"binding table schema")
    by={}
    for r in tab:
        chk(None not in r and None not in r.values(),"binding row width")
        cv=(r["category"],int(r["view"]))
        chk(cv not in by and cv[0] in classes and 0<=cv[1]<views and r["view"]==str(cv[1]) and hx(r["ids"]),"binding row coordinates")
        by[cv]=(r["ids"],int(r["n"]))
    chk(len(by)==len(classes)*views,"binding total")
    results={};all_ids=set();all_opaque=set();seen_paths=set()
    masks=nomasks=phys_bytes=0
    for c in classes:
        rows=doc["classes"][c]; ids=[];out=[]; yy=[]; old=idx["classes"][c]["ids"]
        chk(type(rows)==type(old)==list and len(rows)==n_expected[c]==len(old),"specimen count")
        for i,r in enumerate(rows):
            chk(type(r) is dict and set(r)=={"id","label","frames"},"instance schema")
            raw=r["id"]; y=r["label"];ff=r["frames"]
            chk(type(raw) is str and bool(raw) and not any(z in raw for z in ("\n","\r","\0")) and (c,raw) not in all_ids,"instance identity");all_ids.add((c,raw))
            expected=hmac.new(key,b"TASK-023\x00"+c.encode("utf8")+b"\x00"+raw.encode("utf8"),hashlib.sha256).hexdigest()
            chk(hx(old[i]) and hmac.compare_digest(expected,old[i]) and old[i] not in all_opaque,"object HMAC or position")
            all_opaque.add(old[i]); ids.append(raw);out.append(old[i]);chk(type(y)==int and y in (0,1),"metadata label type");yy.append(y)
            chk(type(ff) is list and len(ff)==views,"view count")
            for v,row in enumerate(ff):
                chk(type(row) is list and len(row)==lamps,"lamp count")
                merged=None
                for l,rec in enumerate(row,1):
                    chk(type(rec) is dict and type(rec.get("view_index"))==int and type(rec.get("lamp"))==int and rec["view_index"]==v and rec["lamp"]==l,"slot position")
                    kind=rec.get("kind");chk(kind in ("NoMask","mask"),"slot kind")
                    chk(set(rec)==({"view_index","lamp","kind"} if kind=="NoMask" else {"view_index","lamp","kind","path","bytes","sha256","geometry"}),"slot fields")
                    if kind=="NoMask":sig=("NoMask",)
                    else:
                        name=rec["path"];geo=rec["geometry"];b=rec["bytes"];digest=rec["sha256"]
                        chk(type(name) is str and bool(name) and not name.startswith("/") and "\\" not in name and ":" not in name and all(s not in (".","..","") for s in name.split("/")),"mask path form")
                        chk(hx(digest) and type(b)==int and b>24 and type(geo)==list and all(type(q)==int for q in geo) and geo==[1024,1024],"source signature")
                        sig=(kind,name,b,digest)
                    if merged is None:merged=sig
                    chk(sig==merged,"mixed NoMask or nonshared native source")
                if merged[0]=="NoMask":nomasks+=lamps
                else:
                    p=merged[1].casefold();chk(p not in seen_paths,"source reused across instance/view")
                    seen_paths.add(p);phys_bytes+=merged[2];masks+=lamps
        chk(sum(v==0 for v in yy)==normal[c],"normal stratum")
        ordered=sha("\n".join(ids).encode("utf8"))
        chk(all(by[c,v]==(ordered,n_expected[c]) for v in range(views)),"historic identity/order")
        results[c]={"id_label_sequence_sha256":commitment(out,yy),"objects":len(yy),"normal":yy.count(0),"abnormal":yy.count(1),"checked_order_rows":views}
    counts=dict(objects=sum(x["objects"]for x in results.values()),normal=sum(x["normal"]for x in results.values()),abnormal=sum(x["abnormal"]for x in results.values()),view_bindings=len(by),views=sum(n_expected.values())*views,mask_slots=masks,nomask_slots=nomasks,native_views=len(seen_paths),native_bytes=phys_bytes)
    if expected_amount:chk(counts==expected_amount,"cohort and source totals")
    return dict(schema="task023a-independent-identity-only-witness-v1",status="PASS",sequence_framing="SHA256(concat(bytes.fromhex(opaque_id), uint8(metadata.label)) by index order); no per-ID exports",counts=counts,classes=results,prediction_arrays_read=0,pixel_files_read=0,score_calls=0)
def read_pin(p,d):
    chk(hx(d) and p.is_absolute() and p.resolve(strict=True)==p and not p.is_symlink(),"invalid fixed mount")
    chk(os.statvfs(p).f_flag & os.ST_RDONLY,"mount must be read-only")
    fd=os.open(p,os.O_RDONLY|os.O_NOFOLLOW|os.O_CLOEXEC)
    with os.fdopen(fd,"rb")as f:
        st=os.fstat(f.fileno());chk(stat.S_ISREG(st.st_mode) and 0<st.st_size<100_000_000,"bounded file")
        b=f.read(st.st_size+1);chk(len(b)==st.st_size and sha(b)==d,"pinned input mismatch");return b
def real():
    b={n:read_pin(Path("/in")/n,h)for n,h in SHAS.items()}
    out=rows_witness(parse(b["source.json"]),parse(b["index.json"]),b["order.csv"],b["secret.bin"],CL,{c:69 if c=="Holder"else 70 for c in CL},{c:20 for c in CL},12,10,dict(objects=699,normal=200,abnormal=499,views=8388,view_bindings=120,mask_slots=50800,nomask_slots=33080,native_views=5080,native_bytes=16969333))
    out["input_sha256"]=SHAS;out["script_sha256"]=sha(Path(__file__).read_bytes());return out
def synthetic():
    import copy
    cases=[];cats=["toy"];key=b"x"*32
    def generate():
        ids=["toyA","toyB","toyC"];rows=[]
        for i,x in enumerate(ids):
            frames=[]
            for v in range(2):
                vs=[]
                for l in range(1,3):
                    r={"kind":"NoMask","view_index":v,"lamp":l}
                    if i==1 and v==1:r.update(kind="mask",path="toy/1.png",sha256="2"*64,bytes=300,geometry=[1024,1024])
                    vs.append(r)
                frames.append(vs)
            rows.append({"id":x,"label":int(i>0),"frames":frames})
        h=sha("\n".join(ids).encode());txt="category,view,n,error,ids,source\n"+"".join(f"toy,{v},3,0,{h},{'0'*64}\n"for v in range(2))
        ix={"schema":"task023-predictions-v1","classes":{"toy":{"ids":[hmac.new(key,b"TASK-023\x00toy\x00"+s.encode(),hashlib.sha256).hexdigest()for s in ids]}}}
        return [{"schema":"task023-label-source-v1","role":"seen-eval-scoring-only","release":REL,"classes":{"toy":rows}},ix,txt.encode(),key]
    def run(a):return rows_witness(*a,cats,{"toy":3},{"toy":1},2,2)
    correct=run(generate());chk(correct["counts"]==dict(objects=3,normal=1,abnormal=2,view_bindings=2,views=6,mask_slots=2,nomask_slots=10,native_views=1,native_bytes=300),"toy accounting");cases.append("metadata and shared lamps including empty abnormal")
    for case in range(11):
        a=generate();rr=a[0]["classes"]["toy"];xx=a[1]["classes"]["toy"]["ids"]
        if case==0:xx[0],xx[1]=xx[1],xx[0]
        if case==1:a[3]=b"z"*32
        if case==2:rr[0]["label"]=True
        if case==3:rr[0]["id"]=rr[1]["id"]
        if case==4:rr[1]["frames"][1][0]["lamp"]=2
        if case==5:rr[1]["frames"][1][1].update(path="toy/other.png")
        if case==6:rr[2]["frames"][1]=copy.deepcopy(rr[1]["frames"][1])
        if case==7:rr[1]["frames"][1][1]={"kind":"NoMask","view_index":1,"lamp":2}
        if case==8:a[2]=a[2].replace(b"toy,1",b"toy,0")
        if case==9:a[2]=a[2].replace(sha(b"toyA\ntoyB\ntoyC").encode(),b"c"*64)
        if case==10:rr[1]["frames"][1][1]["geometry"]=[224,224]
        try:run(a)
        except ValueError:cases.append("rejected_fixture_%02d"%case)
        else:raise RuntimeError("expected synthetic rejection")
    a=generate();rr=a[0]["classes"]["toy"];rr[0]["label"],rr[2]["label"]=rr[2]["label"],rr[0]["label"]
    changed=run(a);chk(changed["counts"]==correct["counts"] and changed["classes"]["toy"]["id_label_sequence_sha256"]!=correct["classes"]["toy"]["id_label_sequence_sha256"],"independent actual label order commitment");cases.append("unchanged margins but altered labels change ordered commitment")
    return {"schema":"task023a-independent-identity-synthetic-v1","status":"PASS","checks":len(cases),"cases":cases,"real_inputs":0,"script_sha256":sha(Path(__file__).read_bytes())}
if __name__=="__main__":
    try:
        chk(sys.argv[1:] in (["--self-test"],["--admitted-custody-child"]),"requires explicit role")
        print(json.dumps(synthetic() if sys.argv[1]=="--self-test" else real(),sort_keys=True,separators=(",",":"),allow_nan=False))
    except Exception as e:
        print(json.dumps({"status":"STOP_FAILED_IDENTITY_WITNESS","error_type":type(e).__name__}));sys.exit(1)
