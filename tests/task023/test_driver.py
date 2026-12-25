"""Small CPU-only integration fixtures. No datasets, assets, CUDA or scientific claims."""
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch, Mock
import numpy as np
from tools.task023 import experiment as x, engine as e, phase as p, common as c, predict, normal
from tools.attribution import phase_math as pm

def H(v):return hashlib.sha256(str(v).encode()).hexdigest()
def write(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj))

def normal_job(root):
    state=root/"task023-s-reg4-seen-v1";state.mkdir()
    cats={}
    for role in ["fit","calibration","development","seen-rgb"]:
        catalog=root/(role+"-catalog");catalog.mkdir()
        proof=root/(role+"-proof.json")
        write(proof,dict(schema="task023-role-proof-v1",release=c.CFG["release"],role=role,
            catalog_sha256=H(role),task_key_commitment_sha256=H("key"),authority_manifest_sha256=H(role+"authority")))
        cats[role]=dict(root=str(catalog),sha256=H(role),proof=str(proof),proof_sha256=c.sha(proof))
    code=root/"source";code.mkdir();weight=root/"weight";weight.write_bytes(b"synthetic")
    job=root/"job.json"
    write(job,dict(schema="task023-normal-job-v1",model_source=str(code),weight=str(weight),
        private_root=str(state),normal_catalogs={r:cats[r] for r in ["fit","calibration","development"]},
        exclusive_resource_window="dedicated-or-formal-timing-released",asset_approval_scope="existing-reviewed-local-only"))
    return job,state,cats

def catalog_for(role):
    return {k:dict(ids=[H(role+k)],frames=[[[] for _ in range(12)]]) for k in c.CL}

def prev(state,role,producer,job_sha,key=H("key"),ids=()):
    write(state/x.STATES[role]/"receipt.json",dict(verdict="PASS",producer_commit_sha=producer,
        job_sha256=job_sha,task_key_commitment_sha256=key,identity_checksums=list(ids)))

class DriverTests(unittest.TestCase):
    def test_role_selection_and_prior_key(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);job,state,cats=normal_job(root);producer="b"*40
            with patch.object(x,"frozen_source",return_value=producer),patch.object(x,"open_catalog",side_effect=lambda r,role,h:catalog_for(role)) as opened:
                s=x.Session(job,"probe")
                self.assertEqual(opened.call_args.args[1],"fit")
                self.assertEqual(s.folder,state/"probe")
                prev(state,"probe",producer,c.sha(job))
                fit=x.Session(job,"fit")
                self.assertEqual(fit.role,"fit")
                self.assertEqual(opened.call_args.args[1],"fit")
                prev(state,"fit",producer,c.sha(job),ids=fit.idset)
                cal=x.Session(job,"calibration")
                self.assertEqual(opened.call_args.args[1],"calibration")
                prev(state,"calibration",producer,c.sha(job),ids=cal.idset)
                d=x.Session(job,"development")
                self.assertEqual(opened.call_args.args[1],"development")
                prev(state,"development",producer,c.sha(job),ids=d.idset)
                r=x.Session(job,"seen-rgb",seen=cats["seen-rgb"])
                self.assertEqual(r.folder,state/"prediction")
                self.assertEqual(opened.call_args.args[1],"seen-rgb")
                prev(state,"development",producer,c.sha(job),key=H("changed"))
                with self.assertRaisesRegex(ValueError,"mixed pseudonym"):x.Session(job,"seen-rgb",seen=cats["seen-rgb"])
    def test_predicate_attestation_before_catalog(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);job,state,cats=normal_job(root)
            rec=cats["fit"];proof=Path(rec["proof"]);doc=json.loads(proof.read_text())
            doc["role"]="calibration";write(proof,doc)
            j=json.loads(job.read_text());j["normal_catalogs"]["fit"]["proof_sha256"]=c.sha(proof);write(job,j)
            with patch.object(x,"frozen_source",return_value="b"*40),patch.object(x,"open_catalog") as opened:
                with self.assertRaisesRegex(ValueError,"wrong role attestation"):x.Session(job,"probe")
                opened.assert_not_called()
    def test_role_overlap_and_prior_job_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);job,state,cats=normal_job(root);producer="b"*40
            prev(state,"probe",producer,c.sha(job))
            with patch.object(x,"frozen_source",return_value=producer),patch.object(x,"open_catalog",side_effect=lambda r,role,h:catalog_for(role)):
                q=x.Session(job,"fit")
                q.start()
                with self.assertRaises(FileExistsError):q.start()
                prev(state,"fit",producer,c.sha(job),ids=[H(H("calibration"+c.CL[0]))])
                with self.assertRaisesRegex(ValueError,"overlapping role"):x.Session(job,"calibration")
                prev(state,"fit",producer,H("wrong-job"))
                with self.assertRaisesRegex(ValueError,"prerequisite incomplete"):x.Session(job,"calibration")
    def test_rgb_wrong_slot_before_decode(self):
        s=object.__new__(x.Session);s.catalog={"Bird":dict(ids=[H("a")],frames=[[[dict(category="Bird",opaque_id=H("a"),view_index=0,lamp=2)]]])}
        s.read_images=0
        with patch.object(x,"rgb_bytes") as raw:
            with self.assertRaisesRegex(ValueError,"misbound frame"):s.rgb("Bird",0,0,1)
            raw.assert_not_called()
    def test_small_map_class_phase_integration(self):
        # Distances stand in for the encoder/matcher, not for phase math. All
        # native grid shapes, ten lamps, 12 views, pair selections, the actual
        # align/readout/P transfer and method export paths are exercised.
        rng=np.random.default_rng(42)
        fit_aligned=rng.random((18,10,4,63,63),dtype=np.float32)*.1
        groups=x.historical_groups("Bird",0)
        # One distinct frozen design per view, using actual phase mathematics.
        pars={}
        for j in range(12):
            q=p.make_design(fit_aligned,0,j)
            q["M234"]={k:list(v) for k,v in x.historical_groups("Bird",j).items()}
            q["bank"]={ph:dict(gamma=.02) for ph in c.PHASES}
            pars[str(j)]=q
        session=SimpleNamespace(identities=lambda _:["query0","query1"],rgb=lambda ca,j,lo,hi:np.zeros((hi-lo,10,3,1,1),dtype=np.uint8),enc_images=0,guard=lambda:None)
        fitrec={"ids":[f"fit{i}" for i in range(18)],"views":pars}
        def encode(net,rgb,ph):return (len(rgb),ph)
        def distances(q,bank,gamma,ids,refs):
            n,ph=q;self.assertEqual(ph,bank);h,w=e.spec(ph)
            yy,xx=np.indices((h,w),dtype=np.float32)
            arr=np.stack([np.stack([(.01*(l+1)+.0001*yy+.0002*xx+.001*i+.0003*c.PHASES.index(ph)).astype(np.float32) for l in range(10)]) for i in range(n)])
            return arr,arr.mean(axis=1,dtype=np.float32)
        # No torch is installed here. Use an independent NumPy implementation
        # of the projection for this synthetic driver test (not runtime parity).
        def interp(a,u):
            u=np.clip(u,0,a.shape[0]-1)
            lo=u.astype(int);hi=np.minimum(lo+1,a.shape[0]-1);t=(u-lo).astype(a.dtype)
            b=a[:,lo]*(1-t)+a[:,hi]*t
            return b[lo,:]*(1-t[:,None])+b[hi,:]*t[:,None]
        def synthetic_readout(a):
            if a.shape==(32,32):return interp(a,(np.arange(224)+.5)/7-.5)
            b=a[::2,::2]
            return interp(b,(np.arange(224)+.5)/7-.5)+interp(a-p.lift(b),(np.arange(224)+.5-3.5)/3.5)
        with tempfile.TemporaryDirectory() as tmp,patch.object(e,"readout",side_effect=synthetic_readout),patch.object(x,"fit_class",return_value=fitrec),patch.object(x,"load_bank",side_effect=lambda s,cat,j,ph,par:ph),patch.object(e,"encode",side_effect=encode),patch.object(e,"distances",side_effect=distances):
            maps,rows,q99=x.map_class(session,None,"Bird",Path(tmp),keep_native=True)
            self.assertEqual(session.enc_images,2*12*40)
            self.assertEqual(len(rows),24)
            self.assertEqual(set(maps),set(c.METHODS))
            self.assertEqual(set(q99),{"A","B"})
            for method in c.METHODS:
                a=np.load(Path(tmp)/(method+".npy"),mmap_mode="r",allow_pickle=False)
                self.assertEqual(a.shape,(2,12,224,224));self.assertEqual(a.dtype,np.float32)
                self.assertTrue(np.isfinite(a).all())
            self.assertTrue(np.array_equal(np.sort(maps["P"][0],axis=None),np.sort(maps["A"][0],axis=None)))
    def test_readonly_bank_hash_and_tamper(self):
        with tempfile.TemporaryDirectory() as tmp,patch.object(e,"spec",return_value=(2,2)):
            root=Path(tmp);pfile=root/"fit/Bird/00-O.npy";pfile.parent.mkdir(parents=True)
            a=np.zeros((18,10,2,2,384),dtype=np.float16);np.save(pfile,a)
            s=SimpleNamespace(root=root,producer="b"*40)
            q=dict(path="Bird/00-O.npy",role="fit",shape=list(a.shape),category="Bird",view=0,phase="O",
                   gamma=.001,sha256=c.sha(pfile),producer_commit_sha=s.producer,weight_sha256=c.CFG["weight_sha256"])
            arr=x.load_bank(s,"Bird",0,"O",{"bank":{"O":q}})
            self.assertFalse(arr.flags.writeable)
            with self.assertRaises(ValueError):arr[0]=1
            q["category"]="Car"
            with self.assertRaisesRegex(ValueError,"wrong bank type"):x.load_bank(s,"Bird",0,"O",{"bank":{"O":q}})
            q["category"]="Bird";q["sha256"]=H("tamper")
            with self.assertRaisesRegex(ValueError,"bank content identity"):x.load_bank(s,"Bird",0,"O",{"bank":{"O":q}})
    def test_footprint_and_probe_disk_reject(self):
        fp=e.footprint()
        cells=32*32+2*31*32+31*31
        self.assertEqual(fp["patches_per_lamp_four_phases"],cells)
        self.assertEqual(fp["bank_bytes"],18*10*cells*384*2*10*12)
        self.assertEqual(fp["seen_maps_bytes"],699*12*224**2*4*6)
        self.assertEqual(fp["physical_images"]["seen-rgb"],699*12*40)
        s=SimpleNamespace(guard=lambda:None,root=Path("/tmp"),rgb=Mock())
        fake_torch=SimpleNamespace()
        with patch.dict("sys.modules",{"torch":fake_torch,"psutil":SimpleNamespace()}),patch.object(x.shutil,"disk_usage",return_value=SimpleNamespace(free=20*x.GIB)):
            with self.assertRaisesRegex(ValueError,"BLOCKED_COMPUTE_DISK"):x.probe(s,None)
            s.rgb.assert_not_called()
    def test_probe_positive_synthetic_forecast(self):
        class Fake:
            root=Path("/tmp");enc_images=0;rss=64<<20;allocated=128<<20
            def identities(self,c):return [str(i) for i in range(18)]
            def rgb(self,c,j,lo,hi):return np.zeros((hi-lo,10),np.uint8)
            def guard(self):pass
            def evidence(self):return {}
        torch=SimpleNamespace(cuda=SimpleNamespace(synchronize=lambda:None,get_device_properties=lambda _:SimpleNamespace(total_memory=24*x.GIB),get_device_name=lambda _:"fixture-only"),__version__="fixture",version=SimpleNamespace(cuda="none"))
        psutil=SimpleNamespace(virtual_memory=lambda:SimpleNamespace(total=32*x.GIB))
        def encode(net,rgb,ph):return np.zeros((len(rgb),1),np.float16)
        def distances(q,z,g,ids,refs,fit):
            if fit is True:return None
            self.assertEqual(fit,"probe-loo");self.assertEqual(len(ids),2)
            return np.zeros((2,10,32,32),np.float32),None
        s=Fake()
        with patch.dict("sys.modules",{"torch":torch,"psutil":psutil}),patch.object(x.shutil,"disk_usage",return_value=SimpleNamespace(free=1<<40)),patch.object(e,"encode",side_effect=encode),patch.object(e,"gamma",return_value=.1),patch.object(e,"distances",side_effect=distances),patch.object(e,"pack",return_value=None),patch.object(x,"aligned_object",return_value=np.zeros((10,4,63,63),np.float32)),patch.object(e,"readout",return_value=np.zeros((224,224),np.float32)),patch.object(x.time,"monotonic",side_effect=[0,1,1,3]):
            result=x.probe(s,None)
        self.assertEqual(result["fit_view_18_seconds"],1)
        self.assertEqual(result["query_view_2_seconds"],2)
        self.assertEqual(result["stage_seconds_estimate"]["fit"],180)
        self.assertEqual(result["stage_seconds_estimate"]["seen-rgb"],1.5*12*699)
        self.assertEqual(result["operational_work_space_min"],e.footprint()["bank_bytes"]+e.footprint()["seen_maps_bytes"]+10*x.GIB)
        self.assertEqual(s.enc_images,18*40+2*40)
        self.assertTrue(result["forecast_not_timing"])
    def test_partial_class_resume_stops_before_session(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);job,state,cats=normal_job(root)
            folder=state/"prediction";folder.mkdir()
            (folder/"Bird").mkdir()
            args=SimpleNamespace(job=job,freeze_sha256=H("freeze"),catalog_sha256=H("catalog"),proof_sha256=H("proof"),resume=True)
            write(folder/"attempt.json",dict(producer_commit_sha="b"*40,freeze_sha256=args.freeze_sha256,
                source_catalog_sha256=args.catalog_sha256,source_proof_sha256=args.proof_sha256,job_sha256=c.sha(job)))
            (state/"freeze.json").write_text("{}")
            with patch.object(predict,"verify_normal_freeze",return_value={"producer_commit_sha":"b"*40}),patch.object(predict,"Session") as s:
                with self.assertRaisesRegex(ValueError,"partial or out-of-order"):predict.entry(args)
                s.assert_not_called()
    def test_class_seal_provenance_and_shape(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);unit=root/"Bird";unit.mkdir()
            ids=[H("id")];binding=dict(producer_commit_sha="b"*40,freeze_sha256=H("freeze"),source_catalog_sha256=H("catalog"))
            methods={}
            for m in c.METHODS:
                f=unit/(m+".npy");np.save(f,np.ones((1,12,224,224),dtype=np.float32))
                methods[m]=dict(path="Bird/"+m+".npy",sha256=c.sha(f))
            write(unit/"diagnostics.json",[])
            seal=dict(ids=ids,methods=methods,diagnostics_sha256=c.sha(unit/"diagnostics.json"),**binding)
            write(unit/"class-seal.json",seal)
            self.assertEqual(predict.verify_class(root,"Bird",ids,binding)["ids"],ids)
            for k in binding:
                altered=dict(binding);altered[k]=H("unexpected")
                with self.assertRaisesRegex(ValueError,"class seal binding"):predict.verify_class(root,"Bird",ids,altered)
            f=unit/"A.npy";np.save(f,np.ones((1,12,224,224),dtype=np.float64))
            seal["methods"]["A"]["sha256"]=c.sha(f);write(unit/"class-seal.json",seal)
            with self.assertRaisesRegex(ValueError,"invalid sealed predictions"):predict.verify_class(root,"Bird",ids,binding)
            np.save(f,np.full((1,12,224,224),np.nan,dtype=np.float32))
            seal["methods"]["A"]["sha256"]=c.sha(f);write(unit/"class-seal.json",seal)
            with self.assertRaisesRegex(ValueError,"invalid sealed predictions"):predict.verify_class(root,"Bird",ids,binding)
    def test_frozen_source_hash_gate(self):
        files=[f"tools/task023/{i}.py" for i in range(12)]
        receipt=dict(producer_commit_sha="b"*40,sha256={p:H(p) for p in files},
                     historical_tree_ids={k:"blob" for k in ["tools/attribution","vicad_syn","vicad_refinement"]})
        def git(*args):
            if args[0]=="ls-tree":return "\n".join(files)
            if args[0] in ("diff","ls-files"):return ""
            if args[0]=="branch":return c.CFG["branch"]
            if args[0]=="hash-object":return "blob"
            if args[1]==receipt["producer_commit_sha"]+"^":return c.CFG["parent"]
            return "blob"
        with patch.object(c,"load",return_value=receipt),patch.object(c,"git",side_effect=git),patch.object(c,"sha",side_effect=lambda q:H(q.relative_to(c.ROOT).as_posix())):
            self.assertEqual(c.frozen_source(),"b"*40)
            receipt["sha256"][files[0]]=H("altered")
            with self.assertRaisesRegex(ValueError,"source bytes differ"):c.frozen_source()

if __name__=="__main__":unittest.main()
