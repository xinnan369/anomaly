"""Native per-view sharing compatibility only for the independently pinned seen-eval authority.
No pixel resize, label derivation, scoring, output or frozen module adjustment.
"""
from pathlib import Path
import stat,os
from tools.task023 import roles
from tools.task023.common import CL,CFG,require,safehex
SCHEMA='task023-native-mask-sharing-v1'
ROLE='seen-eval-scoring-only'
LAMPS=list(range(1,11))
SHARE_KEYS={'category','id','view_index','path','sha256','bytes','geometry','lamps'}
def source_fields(x):
 return (x['path'],x['sha256'],x['bytes'],tuple(x['geometry']))
def check_source(rec):
 roles._path_parts(rec['path'])
 require(safehex(rec['sha256']) and type(rec['bytes']) is int and rec['bytes']>24 and rec['geometry']==[1024,1024] and all(type(n)is int for n in rec['geometry']),'declared original mask metadata')
class NativeSharing:
 def __init__(self,root,output,source_manifest,source_sha,sharing_manifest,sharing_sha,key_path):
  self.root=roles._root(root)
  path=Path(os.path.abspath(os.fspath(sharing_manifest)))
  source_manifest=Path(os.path.abspath(os.fspath(source_manifest)))
  key_path=Path(os.path.abspath(os.fspath(key_path)))
  require(roles._outside(output,path) and roles._outside(path,self.root) and path!=source_manifest and path!=key_path,'sharing declaration outside source, output and key')
  doc=roles._pinned_json(path,sharing_sha)
  roles._keys(doc,{'schema','role','release','source_manifest_sha256','views'})
  require(doc['schema']==SCHEMA and doc['role']==ROLE and doc['release']==CFG['release'] and doc['source_manifest_sha256']==source_sha,'independent sharing authority not bound to original label manifest')
  require(type(doc['views']) is list,'shared-view declaration list')
  self.declared={};declared_paths=set()
  for v in doc['views']:
   roles._keys(v,SHARE_KEYS)
   require(v['category'] in CL and isinstance(v['id'],str) and v['id'] and not any(k in v['id'] for k in ('\r','\n','\x00')) and type(v['view_index']) is int and 0<=v['view_index']<12 and v['lamps']==LAMPS and all(type(x)is int for x in v['lamps']),'invalid declaration identity/view/lamps')
   check_source(v);kid=(v['category'],v['id'],v['view_index']);pathid=v['path'].casefold()
   require(kid not in self.declared and pathid not in declared_paths,'one native physical path may belong to only one object/view')
   declared_paths.add(pathid);self.declared[kid]=source_fields(v)
  self.consumed=set();self.physical=set();self.paths=set()
 def consume(self,category,original_id,records):
  # The original _records validated exact nested shape, all per-slot fields, geometry and coordinates.
  require(len(records)==120,'native view requires all twelve ten-lamp views')
  for view in range(12):
   group=records[view*10:(view+1)*10];kid=(category,original_id,view)
   require(kid not in self.consumed and [(r['view_index'],r['lamp']) for r in group]==[(view,l)for l in LAMPS],'native sharing wrong slot')
   kinds={r['kind']for r in group}
   if kinds=={'NoMask'}:
    require(kid not in self.declared,'NoMask view has unexpected sharing declaration')
    continue
   require(kinds=={'mask'},'native view contains mixed mask and NoMask')
   meta=source_fields(group[0])
   require(kid in self.declared and self.declared[kid]==meta and all(source_fields(r)==meta for r in group),'undeclared or inconsistent native view sharing')
   for r in group:check_source(r)
   name=meta[0].casefold()
   require(name not in self.paths,'native path reused across object/view')
   # Retain canonical original source checks and reject distinct lexical paths to one inode.
   original=roles._safe_file(self.root,roles._path_parts(group[0]['path']))
   s=original.stat();require(stat.S_ISREG(s.st_mode) and s.st_ino>0,'cannot verify original physical identity')
   ident=(s.st_dev,s.st_ino)
   require(ident not in self.physical and s.st_size==meta[2],'physical mask alias or changed size')
   self.paths.add(name);self.physical.add(ident);self.consumed.add(kid)
 def finish(self):
  require(self.consumed==set(self.declared),'unused or missing native sharing declarations')
