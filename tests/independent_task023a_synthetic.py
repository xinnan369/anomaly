"""TASK-023A reviewer: data-free, model-free tests of frozen #71 math and independent controls."""
import argparse, hashlib, importlib.util, json, math, os
from pathlib import Path
import numpy as np
from PIL import Image, __version__ as pil_version
from scipy import ndimage
TRAIN_FORBIDDEN = True
BASE_SCORER_SHA = "ab4d705c472dea6d2e2ba6dfaeb9544c80781b8e87868e8cf4bbae9d625a27b1"
CL = ("Bird","Car","Cube","Dice","Doll","Holder","Motor","Ring","Teapot","Tube")
M = ("A","B","P","C20","R20","B40")
def sha(b):return hashlib.sha256(b).hexdigest()
def ck(x,n):
    if not x:raise ValueError(n)
def close(a,b,t=2e-12):return bool(np.allclose(a,b,atol=t,rtol=0,equal_nan=True))
def load_kernel(p):
    ck(sha(Path(p).read_bytes())==BASE_SCORER_SHA,"unpinned kernel")
    s=importlib.util.spec_from_file_location("kernel",p);module=importlib.util.module_from_spec(s);s.loader.exec_module(module);return module
def brute_ap(x,m,w):
    # Equation directly from the weighted empirical precision/recall staircase.
    freqs={}
    for i,z in enumerate(w):
        for score, positive in zip(x[i].flat,m[i].flat):
            q=freqs.setdefault(float(score),[0,0]);q[0]+=int(z);q[1]+=int(z)*int(positive)
    t=sum(p[1] for p in freqs.values())
    if t==0:return math.nan
    n=pos=area=0
    for s in sorted(freqs,reverse=True):
        a,b=freqs[s];n+=a;pos+=b
        if b:area+=b/t*pos/n
    return area
def quant(a,q):
    b=sorted(a);index=q*(len(b)-1);i=math.floor(index);fraction=index-i
    return b[i] if not fraction else b[i]+(b[i+1]-b[i])*fraction
def assert_ids(index,candidate):
    ck(list(index)==list(candidate),"identity/order mismatch")
def area_signature(x,cut):
    return np.sum(x>cut,axis=tuple(range(1,x.ndim)),dtype=np.int64)
def geometry(a,method):
    img=Image.fromarray((a>0).astype("uint8")*255,mode="L")
    arr=np.asarray(img.resize((224,224),resample=getattr(Image.Resampling,method)))
    return arr==255 if method=="BILINEAR" else arr>0
def replay(seed,cat,strata,count):
    # Specify direct spawn_key instead of reusing scorer's SeedSequence.spawn list.
    rng=np.random.Generator(np.random.PCG64(np.random.SeedSequence(seed,spawn_key=(cat,))))
    res=np.ones((count+1,len(strata)),np.int32)
    for v in [0,1]:
        ids=np.nonzero(strata==v)[0];res[1:,ids]=rng.multinomial(len(ids),[1/len(ids)]*len(ids),size=count)
    return res
def main(p):
    k=load_kernel(p);checks=[]; evidence={}
    def check(ok,name):
        ck(ok,name);checks.append(name)
    # Strongly gray fixture and deliberately thin components distinguish kernels.
    a=np.zeros((1024,1024),np.uint8);a[80:460,110:550]=1;a[341:696,650:652]=127
    a[100:320,480:770]=200;a[610:975,610:640]=255;a[2::5,7]=17
    b=np.zeros_like(a);b[215:310,80:220]=2;b[190:260,501:620]=88
    h=geometry(a,"BILINEAR");n=geometry(a,"NEAREST")
    check(h.shape==(224,224) and n.dtype==bool and np.any(h!=n),"H and N differ at frozen resolution")
    check(np.array_equal(geometry(a,"BILINEAR"),geometry(np.maximum(np.zeros_like(a),a>0).astype(np.uint8)*255,"BILINEAR")),"H uses nonzero before BILINEAR")
    gray_first=np.asarray(Image.fromarray(a).resize((224,224),Image.Resampling.BILINEAR))==255
    check(np.any(h!=gray_first),"post-resize gray threshold counterexample")
    check(np.array_equal(geometry(b,"NEAREST"),geometry((b>0).astype(np.uint8)*255,"NEAREST")),"N uses nonzero, including gray one")
    check(not geometry(np.zeros_like(a),"NEAREST").any() and not geometry(np.zeros_like(a),"BILINEAR").any(),"NoMask output empty both")
    for name in ["BILINEAR","NEAREST"]:
        z=geometry(a,name);check(np.array_equal(np.logical_or.reduce([z]*10),z),"ten-shared-OR "+name)
        u=geometry(b,name);check(np.array_equal(np.logical_or.reduce([z,u,z,u]),z|u),"explicit lamp union "+name)
    # Swapped objects and views cannot be recognized by global marginal alone.
    try:assert_ids(["a","b"],["b","a"])
    except ValueError:check(True,"swapped object IDs rejected")
    else:raise AssertionError("swapped ID acceptance")
    def chain(x):return sha(b"".join(hashlib.sha256(v.tobytes()).digest() for v in x))
    check(chain([h,n])!=chain([n,h]) and int(h.sum()+n.sum())==int(n.sum()+h.sum()),"per-view chain catches reordering")
    # A diagonal positive pair must form one 8-connected region. At threshold >=196 it is not tiny.
    masks=np.zeros((2,2,33,33),bool);masks[1,0,0:14,0:14]=True #196
    masks[1,0,25,25]=masks[1,0,26,26]=True
    masks[1,1,0:13,0:15]=True #195
    cm=k.population(masks,np.array([0,1]))
    check(cm["positive"]==393 and cm["regions"]==3 and cm["tiny"]==2 and cm["empty_views"]==2,"connected components 8 and strict tiny <196")
    empty=k.population(np.zeros((2,2,3,3),bool),np.array([0,1]))
    check(empty["empty_abnormal_specimens"]==1 and empty["empty_views"]==4,"abnormal with empty mask not relabeled")
    # Exact weighted tied AP probed with negative scores, both types of ties, empty positives and repeated specimens.
    rng=np.random.default_rng(1927)
    for case in range(24):
        x=rng.integers(-2,4,(5,2,2,4)).astype(np.float32)
        m=rng.random(x.shape)<.22
        if case==0:m.fill(False)
        if case==1:x.fill(1)
        w=rng.integers(0,5,(9,len(x)),dtype=np.int32);w[0]=1;w[1]=0
        _,pp,tt=k.ap_tables(x,m);values=k.ap_draws(pp,tt,w)
        check(close(values,[brute_ap(x,m,v) for v in w]),"grouped AP fixture %02d"%case)
    # Independent strict and near cut handling (ties at the normal threshold must not alarm).
    x=np.zeros((2,1,4,6),np.float32);mask=np.zeros(x.shape,bool)
    x[0,0,0,4]=3; x[0,0,0,5]=2; x[1,0,0,:4]=[3,2,2,1]
    mask[1,0,0,:3]=True;x[1,0,1,0:3]=[3,2,1]
    labels=np.array([0,1]);w=np.ones((2,2),np.int32)
    v,r,near=k.evaluate_method(x,mask,labels,2,w)
    check(close(v,[brute_ap(x,mask,w[0])]*2) and (r["tp"],r["fp"])==(1,2),"strict > frozen threshold, tied point AP")
    check(close(r["normal_bg_fpr"],1/24) and close(r["abnormal_bg_fpr"],1/21),"separate normal and abnormal background FPR")
    check(close(r["fixed_recall"],1/3) and r["detected_tiny"]==1 and r["tiny_regions"]==1,"fixed recall and tiny hit")
    check(len(near)==6 and all(t["cut"]==2 and t["actual_recall"]==1 for t in near),"near recall threshold includes tied group")
    check(all(t["fp"]==2 and t["denominator"]==21 and close(t["near_fpr"],2/21) for t in near),"near rings exclude foreground and empty views")
    xx=np.zeros((2,1,35,35),np.float32);mm=np.zeros_like(xx,dtype=bool);mm[1,0,17,17]=True;xx[1,0,17,17]=8
    for dx,dy in ((7,0),(7,1),(14,0),(14,1)):xx[1,0,17+dx,17+dy]=8
    _,_,nn=k.evaluate_method(xx,mm,labels,0,w)
    for rad in (7,14):
        grid=np.indices((35,35));ds=(grid[0]-17)**2+(grid[1]-17)**2;ne=(ds>0)&(ds<=rad**2);hit=np.sum(ne&(xx[1,0]>=8))
        check(all(t["denominator"]==int(ne.sum()) and t["fp"]==int(hit) for t in nn if t["radius"]==rad),"Euclidean ring exact boundary %d"%rad)
    _,r0,n0=k.evaluate_method(xx,np.zeros_like(mm),labels,0,w)
    check(all(t["near_fpr"] is None for t in n0) and r0["fixed_recall"] is None,"empty endpoint stays NA")
    # A/P equal total but not per specimen must fail.
    a=np.array([[[1,1,0]],[[0,0,0]]]);bad=np.array([[[1,0,0]],[[1,0,0]]]);ok=np.flip(a,axis=-1)
    check(np.array_equal(area_signature(a,.5),area_signature(ok,.5)) and not np.array_equal(area_signature(a,.5),area_signature(bad,.5)) and (a>.5).sum()==(bad>.5).sum(),"P/A uses per-object area not total or view")
    # Whole-item stratified pairing, case ordering and original exact child streams.
    draws_by={};weightsha={};W=10000
    selection=np.r_[np.repeat([0],2),np.repeat([1],4)]
    for idx,c in enumerate(CL):
        g=np.random.Generator(np.random.PCG64(np.random.SeedSequence(420232).spawn(10)[idx]))
        qw=k.paired_weights(selection,g,W); independent=replay(420232,idx,selection,W)
        check(np.array_equal(qw,independent) and np.all(qw[:,selection==0].sum(1)==2) and np.all(qw[:,selection==1].sum(1)==4),"420232 matched strata and row order "+c)
        weightsha[c]=sha(qw.astype("<i4").tobytes())
        x=np.resize(np.array([4,1,-1,0,1,2,3,3],np.float32),(6,1,2,4)).copy();x[:2,0,:,0]=5+idx%3
        m=np.zeros_like(x,dtype=bool);m[2:,0,0,0]=True;m[2,0,0,2]=True
        cat={}
        for maskname,my in [("H",m),("N",m|np.roll(m,1,axis=-1))]:
            cat[maskname]={}
            for j,s in enumerate(M):
                xm=np.roll(x,j+(idx%3),axis=-1);_,pp,tt=k.ap_tables(xm,my);r=k.ap_draws(pp,tt,qw);cat[maskname][s]=r
                check(close(r[[0,1,27,W]],[brute_ap(xm,my,qw[b]) for b in [0,1,27,W]]),"paired multiset exact "+c+" "+maskname+" "+s)
        draws_by[c]=cat
    check(len(set(weightsha.values()))==10,"ten distinct random streams")
    summaries={t:k.summary({c:draws_by[c][t] for c in CL}) for t in ("H","N")}
    diffs={}
    for right in ("B","B40"):
        def contrast(t):return np.array([(draws_by[c][t]["C20"]-draws_by[c][t][right])*100 for c in CL])
        ch,cn=contrast("H"),contrast("N")
        for t,mat in (("H",ch),("N",cn)):
            mac=mat.mean(0);rec=summaries[t]["C20-"+right]
            check(close(rec["point_pp"],mac[0]) and close(rec["ordinary95"],[quant(mac[1:],q) for q in (.025,.975)]) and close(rec["adjusted97_5"],[quant(mac[1:],q) for q in (.0125,.9875)]),"point and linear family quantiles "+t+" "+right)
            check(rec["positive_classes"]==sum(mat[:,0]>0) and close(list(rec["leave_one_pp"].values()),[(mat[:,0].sum()-p)/9 for p in mat[:,0]]),"directions and leave-one "+t+" "+right)
        v=(cn-ch).mean(0); alt=np.mean(cn,axis=0)-np.mean(ch,axis=0)
        check(close(v,alt) and close(v[0],summaries["N"]["C20-"+right]["point_pp"]-summaries["H"]["C20-"+right]["point_pp"]),"paired drawwise DID "+right)
        diffs[right]=[float(v[0]),*[quant(v[1:],q) for q in (.025,.975,.0125,.9875)]]
    # Separate artificial covariance case where subtracting marginal CI endpoints is wrong.
    p=np.arange(100)/100;q=p[::-1]
    check(not close([quant(q-p,.025),quant(q-p,.975)],[quant(q,.025)-quant(p,.025),quant(q,.975)-quant(p,.975)]),"DID rows not marginal-endpoint subtraction")
    return {"schema":"task023a-independent-kernel-synthetic-v1","status":"PASS","checks":len(checks),"check_names":checks,"kernel_sha256":BASE_SCORER_SHA,"runner_sha256":sha(Path(__file__).read_bytes()),"versions":{"numpy":np.__version__,"Pillow":pil_version},"seed":420232,"synthetic_draws":W,"toy_weight_sha_by_class":weightsha,"toy_did":[diffs["B"],diffs["B40"]],"real_inputs":0,"new_score_attempts":0}
if __name__=="__main__":
    args=argparse.ArgumentParser();args.add_argument("kernel");a=args.parse_args()
    print(json.dumps(main(a.kernel),sort_keys=True,separators=(",",":"),allow_nan=False))
