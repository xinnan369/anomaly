"""Independent-size synthetic fixtures for the external native-sharing entry.
Actual installed Pillow samples 1024->224. No real source, identity, key, mask, data or GPU."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import unittest,json,hashlib,hmac,copy,os,sys
import numpy as np
from PIL import Image,__version__ as pillow_version
from tools.task023 import labelprep as frozen,score
from tools.task023.scoring import population
import labelprep_shared_native_v1 as lp
from native_shared_contract import NativeSharing,SCHEMA,LAMPS
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,obj):p.write_text(json.dumps(obj,sort_keys=True),encoding='utf-8');return sha(p)
def coords():
 # Independently encode the source coordinate as a 32-bit integer image. The mask path remains frozen L/NEAREST.
 v=np.broadcast_to(np.arange(1024,dtype=np.int32),(2,1024)).copy()
 w=np.asarray(Image.fromarray(v).resize((224,2),resample=Image.Resampling.NEAREST))
 assert w.shape==(2,224) and np.array_equal(w[0],w[1]) and np.all(np.diff(w[0])>0)
 return w[0].astype(np.int64)
def blank():
 return [[dict(view_index=v,lamp=l,kind='NoMask')for l in LAMPS]for v in range(12)]
def maskrow(view,meta):
 return [dict(view_index=view,lamp=l,kind='mask',**meta)for l in LAMPS]
def identity(key,c,x):return hmac.new(key,('TASK-023\0'+c+'\0'+x).encode(),hashlib.sha256).hexdigest()
class TestNative(unittest.TestCase):
 def setUp(self):
  self.tmp=TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.r=Path(self.tmp.name).resolve()
  self.src=self.r/'source';self.src.mkdir();self.out=self.r/'private'/'labels-pack';self.out.parent.mkdir()
  self.key=self.r/'mock-key';self.key.write_bytes(bytes(range(32)))
  self.srcman=self.r/'source.json';self.sharing=self.r/'sharing.json'
  self.ids=['toy-normal','toy-defect']
  self.mask=np.zeros((224,224),bool);self.mask[10:23,40:55]=True;self.mask[90:104,130:144]=True
  coords2=coords();big=np.zeros((1024,1024),np.uint8);big[np.ix_(coords2,coords2)]=self.mask.astype(np.uint8)*255
  path=self.src/'mask-a.png';Image.fromarray(big).save(path)
  path2=self.src/'mask-b.png';Image.fromarray(big.copy()).save(path2)
  self.meta=dict(path=path.name,sha256=sha(path),bytes=path.stat().st_size,geometry=[1024,1024])
  self.meta2=dict(path=path2.name,sha256=sha(path2),bytes=path2.stat().st_size,geometry=[1024,1024])
  self.rows=[dict(id=x,label=i,frames=blank())for i,x in enumerate(self.ids)]
  self.rows[1]['frames'][3]=maskrow(3,self.meta)
 def declaration(self,c='Bird',obj=None,v=3,meta=None):
  return dict(category=c,id=self.ids[1] if obj is None else obj,view_index=v,lamps=LAMPS.copy(),**copy.deepcopy(self.meta if meta is None else meta))
 def pin(self,rows=None,views=None):
  doc=dict(schema=lp.SOURCE_SCHEMA,role=lp.ROLE,release=lp.CFG['release'],classes={'Bird':self.rows if rows is None else rows})
  s=write(self.srcman,doc)
  t=write(self.sharing,dict(schema=SCHEMA,role=lp.ROLE,release=lp.CFG['release'],source_manifest_sha256=s,views=[self.declaration()]if views is None else views))
  return s,t
 def contract(self,views=None):
  a,b=self.pin(views=views);return NativeSharing(self.src,self.out,self.srcman,a,self.sharing,b,self.key)
 def use(self,obj=None,c='Bird',frames=None,views=None):
  n=self.contract(views);n.consume(c,self.ids[1]if obj is None else obj,list(lp._records(self.rows[1]['frames']if frames is None else frames)));n.finish();return n
 def test_exact_actual_nearest_grid(self):
  y,x=np.indices((1024,1024))
  a=((x*29+y*47+(x//7)*(y//11))%11<5).astype(np.uint8)
  f=self.src/'grid.png';Image.fromarray(a*255).save(f)
  r=dict(view_index=0,lamp=1,kind='mask',path=f.name,sha256=sha(f),bytes=f.stat().st_size,geometry=[1024,1024])
  actual=lp._mask(self.src,r);expected=a[np.ix_(coords(),coords())]!=0
  np.testing.assert_array_equal(actual,expected);self.assertEqual(actual.shape,(224,224));self.assertEqual(actual.dtype,bool)
  self.assertEqual(lp._mask.__code__.co_code,frozen._mask.__code__.co_code)
  # Measure ten independent binary L planes through the exact frozen routine in both axes.
  yy,xx=np.indices((1024,1024));xx0=np.zeros((224,224),np.int16);yy0=xx0.copy()
  for axis,grid in [('x',xx),('y',yy)]:
   found=np.zeros((224,224),np.int16)
   for bit in range(10):
    img=np.asarray((grid>>bit)&1,dtype=np.uint8)*255;f=self.src/f'{axis}-{bit}.png';Image.fromarray(img).save(f)
    rec=dict(view_index=0,lamp=1,kind='mask',path=f.name,sha256=sha(f),bytes=f.stat().st_size,geometry=[1024,1024])
    found|=lp._mask(self.src,rec).astype(np.int16)<<bit
   if axis=='x':np.testing.assert_array_equal(found,np.broadcast_to(coords(),(224,224)))
   else:np.testing.assert_array_equal(found,np.broadcast_to(coords()[:,None],(224,224)))
  c=coords();ideal=((2*np.arange(224)+1)*1024)//448
  stepped=[];scale=1024/224;center=scale/2
  for _ in range(224):stepped.append(int(center));center+=scale
  np.testing.assert_array_equal(c,np.asarray(stepped));self.assertEqual(hashlib.sha256(np.asarray(c,dtype='<u2').tobytes()).hexdigest(),'5090a8d6b9ed42a9844d977c285c117341047f7d06c861f25071c085e97af30a')
  print('MEASURED_AXIS_SHA256',hashlib.sha256(np.asarray(c,dtype='<u2').tobytes()).hexdigest(),'IDEAL_TIE_DIFFERENCES',int(np.sum(c!=ideal)),flush=True)
 def test_declared_native_and_full_Nomask(self):
  nr=self.contract();nr.consume('Bird',self.ids[0],list(lp._records(blank())));nr.consume('Bird',self.ids[1],list(lp._records(self.rows[1]['frames'])));nr.finish()
  self.assertEqual(len(nr.physical),1)
 def test_distinct_origins_identical_content_allowed(self):
  frames=copy.deepcopy(self.rows[1]['frames']);frames[4]=maskrow(4,self.meta2)
  x=self.use(frames=frames,views=[self.declaration(),self.declaration(v=4,meta=self.meta2)])
  self.assertEqual(len(x.physical),2)
 def test_undeclared_native_mask(self):
  with self.assertRaisesRegex(ValueError,'undeclared'):self.use(views=[])
 def test_declared_mask_with_noMask(self):
  with self.assertRaisesRegex(ValueError,'NoMask'):self.use(frames=blank())
 def test_unused_declaration(self):
  with self.assertRaisesRegex(ValueError,'unused'):self.use(views=[self.declaration(),self.declaration(obj='nonmanifest-toy-object',v=5,meta=self.meta2)])
 def test_missing_lamp(self):
  x=copy.deepcopy(self.rows[1]['frames']);x[3].pop()
  with self.assertRaisesRegex(ValueError,'lamp count'):self.use(frames=x)
 def test_duplicate_or_wrong_lamp(self):
  x=copy.deepcopy(self.rows[1]['frames']);x[3][2]['lamp']=4
  with self.assertRaisesRegex(ValueError,'slot coordinates'):self.use(frames=x)
 def test_wrong_view_coordinate(self):
  x=copy.deepcopy(self.rows[1]['frames']);x[3][1]['view_index']=2
  with self.assertRaisesRegex(ValueError,'slot coordinates'):self.use(frames=x)
 def test_mixed_NoMask(self):
  x=copy.deepcopy(self.rows[1]['frames']);x[3][2]=blank()[3][2]
  with self.assertRaisesRegex(ValueError,'mixed'):self.use(frames=x)
 def test_inconsistent_reference_fields(self):
  for k,v in [('sha256','0'*64),('bytes',self.meta['bytes']+1),('path',self.meta2['path']),('geometry',[1024.,1024.])]:
   with self.subTest(k=k):
    x=copy.deepcopy(self.rows[1]['frames']);x[3][8][k]=v
    with self.assertRaises(ValueError):self.use(frames=x)
 def test_cross_view_repeated_original(self):
  with self.assertRaisesRegex(ValueError,'only one'):self.contract([self.declaration(),self.declaration(v=4)])
 def test_cross_object_repeated_original(self):
  with self.assertRaisesRegex(ValueError,'only one'):self.contract([self.declaration(),self.declaration(obj='different')])
 def test_cross_class_repeated_original(self):
  with self.assertRaisesRegex(ValueError,'only one'):self.contract([self.declaration(),self.declaration(c='Car')])
 def test_wrong_source_declaration(self):
  with self.assertRaisesRegex(ValueError,'undeclared'):self.use(views=[self.declaration(meta=self.meta2)])
 def test_wrong_object_or_class_declaration(self):
  for args in [dict(obj='other'),dict(c='Car')]:
   with self.subTest(args=args):
    with self.assertRaises(ValueError):self.use(views=[self.declaration(**args)])
 def test_declaration_lamp_or_geom_invalid(self):
  for k,v in [('lamps',[1]*10),('lamps',[True]+list(range(2,11))),('geometry',[1024.,1024.])]:
   d=self.declaration();d[k]=v
   with self.assertRaises(ValueError):self.contract([d])
 def test_sidecar_digest_and_manifest_binding(self):
  a,b=self.pin()
  with self.assertRaises(ValueError):NativeSharing(self.src,self.out,self.srcman,a,self.sharing,'0'*64,self.key)
  with self.assertRaisesRegex(ValueError,'not bound'):NativeSharing(self.src,self.out,self.srcman,'1'*64,self.sharing,b,self.key)
 def test_traversal_guard_preserved(self):
  d=self.declaration();d['path']='../mask.png'
  with self.assertRaisesRegex(ValueError,'path traversal'):self.contract([d])
 def test_physical_alias_different_path(self):
  f=self.src/'alias.png';os.link(self.src/'mask-a.png',f);meta=dict(self.meta,path=f.name)
  frames=copy.deepcopy(self.rows[1]['frames']);frames[4]=maskrow(4,meta)
  with self.assertRaisesRegex(ValueError,'physical mask alias'):self.use(frames=frames,views=[self.declaration(),self.declaration(v=4,meta=meta)])
 def test_symlink_guard_preserved(self):
  f=self.src/'alias.png';f.symlink_to(self.src/'mask-a.png');meta=dict(self.meta,path=f.name)
  x=copy.deepcopy(self.rows[1]['frames']);x[3]=maskrow(3,meta)
  with self.assertRaises(ValueError):self.use(frames=x,views=[self.declaration(meta=meta)])
 def test_source_bytes_pinned_in_original_mask(self):
  a=copy.deepcopy(self.rows[1]['frames'][3][0]);a['sha256']='0'*64
  with self.assertRaisesRegex(ValueError,'mask identity mismatch'):lp._mask(self.src,a)
 def test_exact_boundary_components(self):
  x=np.zeros((2,12,224,224),bool);x[1,3]=self.mask;z=population(x,np.array([0,1]))
  self.assertEqual(z['positive'],391);self.assertEqual(z['regions'],2);self.assertEqual(z['tiny'],1)
 def test_actual_prepare_every_lamp_and_proof(self):
  a,b=self.pin();oid=[identity(self.key.read_bytes(),'Bird',x)for x in self.ids]
  freeze=self.out.parent/'freeze.json';idx={'classes':{'Bird':{'ids':oid}}};shape=(2,12,224,224)
  expected=dict(n=2,normal=1,abnormal=1,views=24,positive=391,regions=2,tiny=1)
  calls=[];orig=lp._mask
  def observe(root,rec):
   calls.append((rec['view_index'],rec['lamp'],rec['kind']));return orig(root,rec)
  with patch.object(lp,'_bind_index',return_value=(freeze,{'producer_commit_sha':'a'*40},idx)),patch.object(lp,'CL',('Bird',)),patch.object(lp,'NORMAL_PER_CLASS',1),patch.object(lp,'EXPECTED_POPULATION',expected),patch.object(lp,'_class_shape',return_value=shape),patch.object(lp,'order_hash',return_value=hashlib.sha256('\n'.join(self.ids).encode()).hexdigest()),patch.object(lp,'_mask',side_effect=observe):
   proof=lp.prepare(freeze,'b'*64,None,'c'*64,self.src,self.srcman,a,self.key,self.out,self.sharing,b)
   self.assertEqual(proof['status'],'PASS');self.assertEqual(proof['population'],expected)
   self.assertEqual(len(calls),240);self.assertEqual([l for v,l,k in calls if k=='mask'],LAMPS)
   masks=np.load(self.out/'Bird.npy',allow_pickle=False);wanted=np.zeros(shape,bool);wanted[1,3]=self.mask;np.testing.assert_array_equal(masks,wanted)
   pack=json.loads((self.out/'labels.json').read_text());self.assertEqual(pack['classes']['Bird']['ids'],oid);self.assertEqual(pack['classes']['Bird']['labels'],[0,1])
   for raw in self.ids+[self.meta['path']]:self.assertNotIn(raw,(self.out/'proof.json').read_text());self.assertNotIn(raw,(self.out/'labels.json').read_text())
   # Undo mock output chmod for tempfile cleanup only.
   self.out.chmod(0o700)
   with self.assertRaisesRegex(ValueError,'create-once'):lp.prepare(freeze,'b'*64,None,'c'*64,self.src,self.srcman,a,self.key,self.out,self.sharing,b)
 def test_existing_gate_before_source(self):
  with patch.object(lp,'_bind_index',side_effect=ValueError('gate blocked')),patch.object(lp,'NativeSharing')as c:
   with self.assertRaisesRegex(ValueError,'gate blocked'):lp.prepare(None,'b'*64,None,'c'*64,None,None,'d'*64,None,self.out,None,'e'*64)
   c.assert_not_called();self.assertFalse(self.out.exists())
if __name__=='__main__':
 print('ACTUAL PILLOW',pillow_version,'NUMPY',np.__version__,flush=True)
 unittest.main(verbosity=2)
