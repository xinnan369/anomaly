"""Independent post-custody checker. Reads only admitted anonymized label package, index metadata and pins; computes no prediction metric.
No image reader or raw source. Streaming bool-NPY parser + sparse graph components; independent of renderer and scipy.ndimage.
"""
import argparse, ast, hashlib, json, os, re, stat, sys, struct
from pathlib import Path
import numpy as np
CL=("Bird","Car","Cube","Dice","Doll","Holder","Motor","Ring","Teapot","Tube")
INDEX="2a5d5777d487b8e045c3ab55cfed50a2aa4358709173829ae53ad0c0e8b778d1"
FREEZE="7b721be6f516985ad17125b9bac970b5ef8be6bcee125533749aae7399df50ee"
H="161562f851d577f14ab7e3a7b8dc10a75d93bf91c4517a9d91fa5fd42e49fc46"
N="eeff1aa8a86dc7ce96d82eb340cd29abf400cf978c4e0ec216837d048e9d0934"
def sha(b):return hashlib.sha256(b).hexdigest()
def ck(x,m):
    if not x:raise ValueError(m)
def hx(x):return type(x)==str and re.fullmatch("[0-9a-f]{64}",x) is not None
def pairs(z):ck(len(z)==len(dict(z)),"duplicate JSON key");return dict(z)
def rfile(p):
    p=Path(p);ck(p.is_absolute() and p.resolve(strict=True)==p and not p.is_symlink() and stat.S_ISREG(p.stat().st_mode) and os.statvfs(p).f_flag & os.ST_RDONLY,"noncanonical or writeable bind")
    return p
def js(p,pin):
    b=rfile(p).read_bytes();ck(hx(pin) and sha(b)==pin,"JSON anchor")
    return json.loads(b,object_pairs_hook=pairs)
def posids(buf):
    ck(buf.count(b"\x00")+buf.count(b"\x01")==len(buf),"bool raw values")
    p=-1;a=set()
    while True:
        p=buf.find(b"\x01",p+1)
        if p<0:return a
        a.add(p)
def comps(s,width):
    # Sparse exact eight-connected graph; each component includes diagonals but not row wrap.
    pending=set(s);r=t=0
    while pending:
        stack=[pending.pop()];n=0
        while stack:
            p=stack.pop();n+=1;col=p%width
            for d in (-width,0,width):
                for dc in [-1,0,1]:
                    nxt=p+d+dc
                    if 0<=col+dc<width and nxt in pending:pending.remove(nxt);stack.append(nxt)
        r+=1;t+=n<196
    return r,t
def readheader(f,shape):
    start=f.read(8);ck(start[:6]==b"\x93NUMPY" and start[6:] in (b"\x01\x00",b"\x02\x00",b"\x03\x00"),"npy magic/version")
    sizes={1:2,2:4,3:4};rawlen=f.read(sizes[start[6]])
    ll=int.from_bytes(rawlen,"little");ck(10<=ll<=16384,"npy header extent");r=f.read(ll)
    z=ast.literal_eval(r.decode("latin1" if start[6]<3 else "utf-8").strip())
    ck(set(z)=={"descr","fortran_order","shape"} and z["descr"]=="|b1" and z["fortran_order"] is False and z["shape"]==shape,"npy geometry/order/type")
    return start+rawlen+r
def read_masks(files,shape,y):
    scopes=tuple(files);nobj,views,h,w=shape;vid=h*w
    stats={z:{k:0 for k in ("positive","regions","tiny","empty_views")}for z in scopes}
    diff={k:0 for k in ("intersection","union","H_only","N_only","different","empty_H","empty_N","empty_both","empty_to_nonempty","nonempty_to_empty","different_views")}
    fh={};rawh={};chain={};fds={}
    try:
        for z,(p,hdr_check) in files.items():
            f=p.open("rb");fds[z]=f;hh=readheader(f,shape);fh[z]=hashlib.sha256(hh);rawh[z]=hashlib.sha256();chain[z]=hashlib.sha256()
        for i in range(nobj):
            for _v in range(views):
                ss={}
                for z in scopes:
                    b=fds[z].read(vid);ck(len(b)==vid,"truncated array")
                    fh[z].update(b);rawh[z].update(b);chain[z].update(hashlib.sha256(b).digest())
                    s=posids(b);ss[z]=s;cnt=len(s)
                    ck(y[i] or not cnt,"unexpected foreground on normal metadata")
                    nr,nt=comps(s,w);st=stats[z];st["positive"]+=cnt;st["regions"]+=nr;st["tiny"]+=nt;st["empty_views"]+=not cnt
                if len(scopes)==2:
                    a,b=ss["H"],ss["N"];ab=len(a&b);ao=len(a)-ab;bo=len(b)-ab
                    for k,v in {"intersection":ab,"union":ab+ao+bo,"H_only":ao,"N_only":bo,"different":ao+bo,"empty_H":not a,"empty_N":not b,"empty_both":not a and not b,"empty_to_nonempty":not a and bool(b),"nonempty_to_empty":bool(a) and not b,"different_views":bool(ao or bo)}.items():diff[k]+=int(v)
        for z in scopes:
            ck(not fds[z].read(1),"trailing npy bytes")
            stats[z].update(objects=nobj,views=nobj*views,npy_file_sha256=fh[z].hexdigest(),mask_sha256=rawh[z].hexdigest(),ordered_view_hash_chain_sha256=chain[z].hexdigest())
        if len(scopes)==2:
            diff.update(tiny_H=stats["H"]["tiny"],tiny_N=stats["N"]["tiny"],tiny_N_minus_H=stats["N"]["tiny"]-stats["H"]["tiny"])
        return stats,diff if len(scopes)==2 else None
    finally:
        for f in fds.values():f.close()
def labelsha(ids,y):
    return sha(b"".join(bytes.fromhex(x)+int(b).to_bytes(1,"little") for x,b in zip(ids,y,strict=True)))
def weights(c,y):
    rng=np.random.Generator(np.random.PCG64(np.random.SeedSequence(420232,spawn_key=(CL.index(c),))))
    w=np.ones((10001,len(y)),dtype="<i4")
    for k in [0,1]:
        sel=[i for i,v in enumerate(y) if v==k];z=len(sel)
        w[1:,sel]=rng.multinomial(z,[1/z]*z,size=10000);ck((w[:,sel].sum(axis=1)==z).all(),"bootstrap size")
    return sha(w.tobytes(order="C"))
def audit():
    # Only externally mounted, fixed anonymous files. Digests of new outputs are bound by detached operator config.
    pinp=rfile("/input/review-pins.json");p=json.loads(pinp.read_bytes(),object_pairs_hook=pairs)
    idx=js("/input/index.json",INDEX);pins={"H":js("/input/history.json",H)["classes"],"N":{k:v["actual"]for k,v in js("/input/nearest.json",N)["classes"].items()}}
    lm=js("/pack/labels.json",p["label_manifest_sha256"]);cu=js("/input/custody.json",p["custody_receipt_sha256"]);iw=js("/input/identity.json",p["identity_receipt_sha256"])
    av=lm["available"];ck(av in (["H"],["N"],["H","N"]) and av==cu["available"] and lm["schema"]=="task023a-labels-v1" and set(lm)=={"schema","prediction_index_sha256","freeze_sha256","classes","available","masks"} and set(lm["masks"])==set(av) and lm["prediction_index_sha256"]==cu["index"]==INDEX and lm["freeze_sha256"]==FREEZE,"package common gate")
    ck(cu["labels_manifest_sha256"]==p["label_manifest_sha256"] and iw["status"]=="PASS" and iw["counts"]==dict(objects=699,normal=200,abnormal=499,views=8388,view_bindings=120,mask_slots=50800,nomask_slots=33080,native_views=5080,native_bytes=16969333),"identity anchors")
    ck(set(idx["classes"])==set(CL)==set(lm["classes"])==set(iw["classes"])==set(cu["identity"]),"class set")
    ck(all(set(lm["masks"][z])==set(CL)for z in av),"truth class coverage")
    all_ids=set();data={};dif={};w_hash={};st={}
    for c in CL:
        shape=(69 if c=="Holder"else 70,12,224,224)
        ids=lm["classes"][c]["ids"];y=lm["classes"][c]["labels"]
        ck(set(lm["classes"][c])=={"ids","labels"} and ids==idx["classes"][c]["ids"] and type(y)==list and len(set(ids))==len(ids)==len(y)==shape[0] and not (all_ids&set(ids)) and all(hx(x)for x in ids) and all(type(z)==int and z in (0,1)for z in y) and y.count(0)==20,"opaque IDs/label order")
        all_ids.update(ids);lh=labelsha(ids,y)
        ck(lh==iw["classes"][c]["id_label_sequence_sha256"]==cu["identity"][c]["id_label_sequence_sha256"],"metadata identity commitment")
        w_hash[c]=weights(c,y);st[c]={"normal":y.count(0),"abnormal":y.count(1),"id_label_sequence_sha256":lh}
        files={}
        for z in av:
            rec=lm["masks"][z][c];ck(set(rec)=={"path","sha256","raw_sha256"} and rec["path"]==f"{z}/{c}.npy","mask path")
            files[z]=(rfile(Path("/pack")/rec["path"]),None)
        stats,d=read_masks(files,shape,y)
        for z in av:
            result=stats[z];ext=lm["masks"][z][c];pr=pins[z][c];made=cu["mask_records"][z][c]
            ck(result["npy_file_sha256"]==ext["sha256"] and result["mask_sha256"]==ext["raw_sha256"],"pack file changed")
            ck(all(result[k]==pr[k] for k in ("objects","views","positive","regions","tiny","mask_sha256")),"frozen target mismatch")
            ck(all(result[k]==made[k] for k in ("objects","views","positive","regions","tiny","mask_sha256","npy_file_sha256","ordered_view_hash_chain_sha256")),"custody producer/output disagreement")
            if z=="N":ck(result["ordered_view_hash_chain_sha256"]==pr["ordered_view_hash_chain_sha256"] and result["npy_file_sha256"]==pr["npy_file_sha256"],"N same saved array/view chain")
        if d is not None:
            dd=cu["difference"][c];ck(all(d.get(k)==v for k,v in dd.items()) and set(d)-set(dd)<= {"different_views"},"custody overlaps")
            dif[c]=d
        data[c]=stats
    return dict(schema="task023a-independent-anonymized-pack-v1",status="PASS",available=av,classes=data,identity=st,difference=dif if len(av)==2 else None,weight_sha256=w_hash,source_label_counts_from_authority=True,identity_witness_sha256=p["identity_receipt_sha256"],pack_sha256=p["label_manifest_sha256"],custody_sha256=p["custody_receipt_sha256"],index_sha256=INDEX,views=8388,objects=699,source_pixels_opened=0,prediction_arrays_opened=0,real_model_calls=0,new_score_attempts=0,review_pins_sha256=sha(pinp.read_bytes()),reviewer_code_sha256=sha(Path(__file__).read_bytes()))
def toy():
    import tempfile
    with tempfile.TemporaryDirectory()as td:
        rs=np.zeros((3,2,33,33),bool);rs[1,0,:14,:14]=True;rs[1,0,20,21]=rs[1,0,21,22]=True;rs[2,1,:13,:15]=True;nr=rs.copy();nr[2,0,0,32]=nr[2,0,1,0]=True
        tests=[];files={}
        for z,v in [("H",rs),("N",nr)]:
            p=Path(td)/(z+".npy");np.save(p,v,allow_pickle=False);files[z]=(p,None)
        m,d=read_masks(files,nr.shape,[0,1,1]);ck(m["H"]["positive"]==393 and m["H"]["regions"]==3 and m["H"]["tiny"]==2 and m["N"]["regions"]==5 and m["N"]["tiny"]==4,"sparse component oracle");tests+=["8-connected border wrap and strict tiny"]
        ck(d["intersection"]==393 and d["union"]==395 and d["empty_to_nonempty"]==1 and d["different_views"]==1 and d["tiny_N_minus_H"]==2,"independent diffs");tests+=["paired overlap/empty/tiny"]
        for z,v in [("H",rs),("N",nr)]:
            ck(m[z]["npy_file_sha256"]==sha(files[z][0].read_bytes()) and m[z]["mask_sha256"]==sha(v.tobytes()) and m[z]["ordered_view_hash_chain_sha256"]==sha(b"".join(hashlib.sha256(x.tobytes()).digest()for ob in v for x in ob)),"stream digest");tests+=["independent streaming NPY and view chain "+z]
        for neg in ["shape","order","dtype","trailing","bool byte"]:
            p=Path(td)/("bad-"+neg+".npy")
            if neg=="order":np.save(p,np.array(rs,order="F"))
            elif neg=="dtype":np.save(p,rs.astype("<i4"))
            else:np.save(p,rs)
            if neg=="trailing":
                with p.open("ab")as f:f.write(b"x")
            if neg=="bool byte":
                with p.open("r+b")as f:f.seek(-1,2);f.write(b"\x02")
            shape=(4,2,33,33) if neg=="shape"else rs.shape
            try:read_masks({"H":(p,None)},shape,[0,1,1,0])
            except ValueError:tests+=["reject "+neg]
            else:raise RuntimeError("bad fixture accepted")
        return {"schema":"task023a-independent-pack-toy-v1","status":"PASS","checks":len(tests),"cases":tests,"real_inputs":0,"script_sha256":sha(Path(__file__).read_bytes())}
if __name__=="__main__":
    try:
        ck(sys.argv[1:] in (["--self-test"],["--admitted-pack-only"]),"requires explicit role")
        print(json.dumps(toy() if sys.argv[1]=="--self-test" else audit(),sort_keys=True,separators=(",",":"),allow_nan=False))
    except Exception as e:
        print(json.dumps({"status":"STOP_PACK_REVIEW","reason":str(e) if type(e)==ValueError and str(e) in ("package common gate","identity anchors","class set","truth class coverage","opaque IDs/label order","metadata identity commitment","mask path","pack file changed","frozen target mismatch","custody producer/output disagreement","N same saved array/view chain","custody overlaps") else type(e).__name__}));sys.exit(1)
