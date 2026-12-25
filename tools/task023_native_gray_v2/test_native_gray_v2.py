"""Production-v2 exact Pillow tests using only artificial PNGs. No actual source/data/labels/GPU."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import unittest,hashlib,hmac,json,copy
import numpy as np
from PIL import Image, __version__
from tools.task023 import labelprep as old
from tools.task023.scoring import population
import labelprep_shared_native_gray_v2 as lp
from native_shared_contract import SCHEMA,LAMPS
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def coords():
 scale=1024/224;x=scale/2;out=[]
 for _ in range(224):out.append(int(x));x+=scale
 return np.asarray(out)
def rec(p,v=0,l=1):
 return dict(view_index=v,lamp=l,kind='mask',path=p.name,sha256=sha(p),bytes=p.stat().st_size,geometry=[1024,1024])
def blanks():
 return [[dict(view_index=v,lamp=l,kind='NoMask')for l in LAMPS]for v in range(12)]
def put(p,d):p.write_text(json.dumps(d,sort_keys=True),encoding='utf-8');return sha(p)
class Gray(unittest.TestCase):
 def setUp(self):
  self.t=TemporaryDirectory();self.addCleanup(self.t.cleanup);self.root=Path(self.t.name).resolve();self.src=self.root/'source';self.src.mkdir()
 def png(self,name,a,mode=None):
  p=self.src/(name+'.png');im=Image.fromarray(a) if mode is None else Image.fromarray(a,mode);im.save(p);return p
 def M(self,p):return lp._mask(self.src,rec(p))
 def test_all_256_native_values_and_actual_coords(self):
  a=np.fromfunction(lambda y,x:(y*17+x*31)%256,(1024,1024),dtype=int).astype(np.uint8)
  self.assertEqual(set(np.unique(a)),set(range(256)))
  p=self.png('all',a);b=self.M(p);ix=coords();self.assertEqual(hashlib.sha256(np.asarray(ix,dtype='<u2').tobytes()).hexdigest(),'5090a8d6b9ed42a9844d977c285c117341047f7d06c861f25071c085e97af30a')
  np.testing.assert_array_equal(b,a[np.ix_(ix,ix)]>0)
 def test_tiny_positive_values_not_thresholded(self):
  ix=coords();a=np.zeros((1024,1024),np.uint8);values=[0,1,7,254,255]
  for j,v in enumerate(values):a[ix[7],ix[10+j]]=v
  out=self.M(self.png('small',a));np.testing.assert_array_equal(out[7,10:15],[False,True,True,True,True]);self.assertEqual(out.sum(),4)
 def test_binary_native_equivalence(self):
  a=np.fromfunction(lambda y,x:((y*5+x*13)%3),(1024,1024),dtype=int).astype(np.uint8);a[a==2]=255
  p=self.png('binary',a);np.testing.assert_array_equal(self.M(p),old._mask(self.src,rec(p)))
 def test_gray_RGB_legacy_binary_pass(self):
  a=np.zeros((1024,1024,3),np.uint8);a[6:400,8:500]=255;p=self.png('rgb-binary',a);np.testing.assert_array_equal(self.M(p),old._mask(self.src,rec(p)))
 def test_gray_RGB_nonbinary_rejected(self):
  a=np.full((1024,1024,3),7,np.uint8)
  with self.assertRaisesRegex(ValueError,'mask is not binary'):self.M(self.png('rgb-gray',a))
 def test_RGB_nongray_rejected(self):
  a=np.zeros((1024,1024,3),np.uint8);a[:,:,1]=255
  with self.assertRaisesRegex(ValueError,'non-grayscale'):self.M(self.png('nongray',a))
 def test_RGBA_gray_nonbinary_rejected(self):
  a=np.full((1024,1024,4),7,np.uint8);a[:,:,3]=255
  with self.assertRaisesRegex(ValueError,'mask is not binary'):self.M(self.png('rgba-gray',a))
 def test_RGBA_bad_alpha_rejected(self):
  a=np.zeros((1024,1024,4),np.uint8);a[:,:,3]=254
  with self.assertRaisesRegex(ValueError,'alpha'):self.M(self.png('badalpha',a))
 def test_RGBA_binary_legacy_pass(self):
  a=np.zeros((1024,1024,4),np.uint8);a[10:80,20:140,:3]=255;a[:,:,3]=255;p=self.png('rgba-binary',a);np.testing.assert_array_equal(self.M(p),old._mask(self.src,rec(p)))
 def test_mode_1_legacy_pass(self):
  a=(np.indices((1024,1024)).sum(axis=0)%7==0);p=self.png('mode1',a);np.testing.assert_array_equal(self.M(p),old._mask(self.src,rec(p)))
 def test_mode_P_rejected(self):
  p=self.src/'palette.png';Image.fromarray(np.zeros((1024,1024),np.uint8),'P').save(p)
  with self.assertRaisesRegex(ValueError,'channel/frame format'):self.M(p)
 def test_mode_I16_rejected(self):
  p=self.png('16bit',np.asarray(np.indices((1024,1024)).sum(axis=0),np.uint16))
  with self.assertRaisesRegex(ValueError,'channel/frame format'):self.M(p)
 def test_wrong_geometry_rejected(self):
  p=self.png('wrongsize',np.full((1023,1024),7,np.uint8))
  with self.assertRaisesRegex(ValueError,'geometry'):self.M(p)
 def test_multiframe_rejected(self):
  p=self.src/'apng.png';a=Image.fromarray(np.zeros((1024,1024),np.uint8));b=Image.fromarray(np.ones((1024,1024),np.uint8));a.save(p,save_all=True,append_images=[b],duration=100,loop=0)
  with self.assertRaisesRegex(ValueError,'channel/frame format'):self.M(p)
 def test_legacy_hash_size_rejected(self):
  p=self.png('hashsize',np.full((1024,1024),7,np.uint8))
  for k,v in [('sha256','a'*64),('bytes',p.stat().st_size+1)]:
   q=rec(p);q[k]=v
   with self.assertRaisesRegex(ValueError,'mask identity mismatch'):lp._mask(self.src,q)
 def test_no_mask_preserved(self):
  actual=lp._mask(self.src,dict(view_index=0,lamp=1,kind='NoMask'));self.assertEqual(actual.shape,(224,224));self.assertEqual(actual.dtype,bool);self.assertFalse(actual.any())
 def test_ten_lamp_actual_prepare_195_196(self):
  out=self.root/'private'/'labels-pack';out.parent.mkdir();ixs=coords();small=np.zeros((224,224),np.uint8);small[10:23,40:55]=7;small[90:104,130:144]=254
  a=np.zeros((1024,1024),np.uint8);a[np.ix_(ixs,ixs)]=small;p=self.png('native7and254',a)
  meta={k:v for k,v in rec(p).items()if k not in ('view_index','lamp','kind')}
  key=self.root/'key';key.write_bytes(bytes(range(32)));ids=['synthetic-normal','synthetic-abnormal'];rows=[dict(id=x,label=i,frames=blanks())for i,x in enumerate(ids)];rows[1]['frames'][3]=[dict(view_index=3,lamp=l,kind='mask',**meta)for l in LAMPS]
  sm=self.root/'source.json';s=put(sm,dict(schema=lp.SOURCE_SCHEMA,role=lp.ROLE,release=lp.CFG['release'],classes={'Bird':rows}));decl=self.root/'sharing.json';d=put(decl,dict(schema=SCHEMA,role=lp.ROLE,release=lp.CFG['release'],source_manifest_sha256=s,views=[dict(category='Bird',id=ids[1],view_index=3,lamps=LAMPS,**meta)]))
  opaque=[hmac.new(key.read_bytes(),('TASK-023\0Bird\0'+i).encode(),hashlib.sha256).hexdigest()for i in ids];shape=(2,12,224,224)
  expected=dict(n=2,normal=1,abnormal=1,views=24,positive=391,regions=2,tiny=1);freeze=out.parent/'freeze.json';idx={'classes':{'Bird':{'ids':opaque}}};calls=[];orig=lp._mask
  def observe(r,x):calls.append((x['kind'],x['view_index'],x['lamp']));return orig(r,x)
  with patch.object(lp,'_bind_index',return_value=(freeze,{'producer_commit_sha':'a'*40},idx)),patch.object(lp,'CL',('Bird',)),patch.object(lp,'NORMAL_PER_CLASS',1),patch.object(lp,'EXPECTED_POPULATION',expected),patch.object(lp,'_class_shape',return_value=shape),patch.object(lp,'order_hash',return_value=hashlib.sha256('\n'.join(ids).encode()).hexdigest()),patch.object(lp,'_mask',side_effect=observe):
   proof=lp.prepare(freeze,'b'*64,None,'c'*64,self.src,sm,s,key,out,decl,d)
   self.assertEqual(proof['population'],expected);self.assertEqual(proof['status'],'PASS');self.assertEqual(len(calls),240);self.assertEqual([l for k,v,l in calls if k=='mask'],LAMPS)
   mask=np.load(out/'Bird.npy',allow_pickle=False);truth=np.zeros(shape,bool);truth[1,3]=small>0;np.testing.assert_array_equal(mask,truth);self.assertEqual(mask.tobytes(),truth.tobytes());out.chmod(0o700)
if __name__=='__main__':print('ACTUAL PILLOW',__version__,'NUMPY',np.__version__,flush=True);unittest.main(verbosity=2)
