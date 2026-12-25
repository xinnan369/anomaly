"""Independent TASK-023A cross-check for the NEW summary and area implementation. Toy only."""
import hashlib,importlib.util,json,math,sys
from pathlib import Path
import numpy as np
CL=("Bird","Car","Cube","Dice","Doll","Holder","Motor","Ring","Teapot","Tube")
M=("A","B","P","C20","R20","B40")
CS=(("C20","B"),("C20","B40"),("C20","R20"),("C20","P"),("P","A"))
def ck(z,label):
    if not z:raise AssertionError(label)
def sf(b):return hashlib.sha256(b).hexdigest()
def q(values,p):
    a=sorted(map(float,values));v=(len(a)-1)*p;lo=math.floor(v);hi=math.ceil(v);return a[lo]+(v-lo)*(a[hi]-a[lo])
def eq(a,b):
    return bool(np.allclose(a,b,rtol=0,atol=5.e-12,equal_nan=True))
def run(p):
    s=importlib.util.spec_from_file_location("new",p);new=importlib.util.module_from_spec(s);s.loader.exec_module(new)
    rng=np.random.default_rng(2924);draw=10000;dm={"H":{},"N":{}};tests=[]
    for c in CL:
        common=rng.random(draw+1);newpart=rng.random(draw+1)
        for z in ("H","N"):
            dm[z][c]={}
            for j,m in enumerate(M):
                a=.42+.11*common+.008*rng.normal(size=draw+1)+j*.001
                dm[z][c][m]=a+(0 if z=="H"else .055*newpart+.005*j*rng.normal(size=draw+1))
    got=new.paired_summary(dm)
    def row(mat,row,name,primary):
        mac=[math.fsum(r[i] for r in mat)/len(mat)for i in range(draw+1)]
        ck(eq(mac[0],row["point_pp"]),"point")
        ck(eq([q(mac[1:],.025),q(mac[1:],.975)],row["ordinary95"]),"95%")
        if primary:ck(eq([q(mac[1:],.0125),q(mac[1:],.9875)],row["adjusted97_5"]),"97.5%")
        else:ck(row["adjusted97_5"] is None,"descriptive interval")
        points=[r[0] for r in mat];pos=sum(v>0 for v in points)
        ck(pos==row["positive_classes"] and set(CL)==set(row["per_class_pp"]),"directions")
        ck(all(eq(mat[j][0],row["per_class_pp"][c]) and eq(math.fsum(v for k,v in enumerate(points)if k!=j)/9,row["leave_one_pp"][c])for j,c in enumerate(CL)),"LOCO and per class")
        tests.append(name);return mac,pos
    for z in dm:
        for m in M:
            pm=[math.fsum(dm[z][c][m][i]for c in CL)/10 for i in range(draw+1)];r=got["masks"][z]["macro_methods"][m]
            ck(eq(pm[0],r["AP"]) and eq([q(pm[1:],.025),q(pm[1:],.975)],r["ordinary95"]),"macro method");tests.append(f"{z} macro {m}")
        for j,(l,b) in enumerate(CS):
            rr=got["masks"][z]["paired_contrasts"][l+"-"+b];mat=[100*(dm[z][c][l]-dm[z][c][b])for c in CL]
            mac,pos=row(mat,rr,f"{z} contrast {l}-{b}",j<2)
            if j<2:
                lb=q(mac[1:],.0125);acc=(pos>=7 and mac[0]>=.2 and lb>0) if j==0 else lb>-.2
                ck((rr["verdict"]=="PASS")==acc,"decision")
    for l,b in CS[:2]:
        data=[100*((dm["N"][c][l]-dm["N"][c][b])-(dm["H"][c][l]-dm["H"][c][b]))for c in CL];r=got["difference_in_differences"]["("+l+"-"+b+")N-("+l+"-"+b+")H"]
        row(data,r,f"paired DID {l}-{b}",True)
    ck(new.paired_summary({"H":dm["H"]})["difference_in_differences"]=={"status":"NA_ONLY_ONE_TEN_CLASS_MASK_VERIFIED"},"single-scope");tests.append("single-scope NA")
    chk=dm["H"]["Bird"]["C20"];tmp=chk[3];chk[3]=float("nan");r=new.paired_summary(dm)
    ck(r["masks"]["H"]["paired_contrasts"]["C20-B"]["ordinary95"] is None and r["difference_in_differences"]["(C20-B)N-(C20-B)H"]["adjusted97_5"] is None,"undefined")
    chk[3]=tmp;tests.append("undefined propagation, no bootstrap drop")
    a=rng.random((2,3,5,7))>.7;b=rng.random(a.shape)>.5
    d=new.mask_differences(a,b);ck(d["symmetric_difference"]==np.count_nonzero(a!=b)and d["intersection"]==np.count_nonzero(a&b) and d["different_views"]==sum((x!=y).any()for xx,yy in zip(a,b)for x,y in zip(xx,yy)),"mask summary");tests.append("paired mask differences")
    x=np.zeros((3,2,3,3),np.float32);x[0,0,0,0]=2;x[0,0,0,1]=1.;bad_p=np.roll(x,1,axis=0)
    bad=new.area_identity(x,bad_p,1,1);ok=new.area_identity(x,x,1,1);ck(bad["matches"]==1 and bad["objects"]==3 and bad["max_abs_pixel_delta"]==1 and bad["A_alarm_pixels"]==bad["P_alarm_pixels"]==1 and ok["matches"]==3,"P/A per item");tests.append("P/A equal sums but different objects")
    return {"schema":"task023a-independent-new-math-toy-v1","checks":len(tests),"status":"PASS","cases":tests,"target_sha256":sf(Path(p).read_bytes()),"review_code_sha256":sf(Path(__file__).read_bytes()),"draws":draw,"truths":2,"real_data_opened":False}
if __name__=="__main__":print(json.dumps(run(sys.argv[1]),sort_keys=True,separators=(",",":")))
