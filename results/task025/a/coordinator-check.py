import numpy as np,json,math,sys
from pathlib import Path
if len(sys.argv)!=2: raise SystemExit('Usage: python coordinator-check.py <private-class-cache-directory>')
r=Path(sys.argv[1])
classes=("Bird","Car","Cube","Dice","Doll","Holder","Motor","Ring","Teapot","Tube")
nr=10000
seeds=np.random.SeedSequence(420250).spawn(10)
keys=['fpr','N_tiny_only','N_tiny_joint','H_tiny_only','H_tiny_joint']
draws={k:[] for k in keys}; points={k:[] for k in keys}
out=[];nrm=abn=alarms=pix=totpix=emptyH=emptyN=0
for c,seed in zip(classes,seeds):
 d=json.loads((r/(c+'.json')).read_text(encoding='utf8'))
 y=np.asarray(d['labels'],dtype=int);n0=int((y==0).sum());n1=int(y.sum())
 assert n0==20 and n1==(49 if c=='Holder' else 50)
 assert all(x=='PASS' for x in d['status'].values()) and d['mask_status']=={'H':'PASS','N':'PASS'}
 v=d['methods']['C20'];s=np.asarray(v['scores'],dtype=float)
 nrm+=n0;abn+=n1;alarms+=int(((s[:,0]>1)&(y==0)).sum());pix+=v['original'][2];totpix+=v['original'][3]
 assert np.isfinite(s).all() and len(s)==len(y)
 u={}; mask={}
 for m in ['N','H']:
  gt,tiny=np.asarray(d['masks'][m]).T
  hit=np.asarray(v['hits'][m]); only=(gt>0)&(gt==tiny)&(y==1)
  assert (hit<=tiny).all() and np.all(gt[y==0]==0)
  if m=='H':emptyH+=int(((gt==0)&(y==1)).sum())
  else:emptyN+=int(((gt==0)&(y==1)).sum())
  mask[m]=(only,tiny,hit)
 # direct order statistic of positives, separate negative and positive score vectors
 def measure(pick,weights):
  ans={}
  def rat(a,b):
   return np.divide(a,b,out=np.full(np.shape(a),np.nan,dtype=float),where=b!=0)
  ans['fpr']=rat((weights*pick*(y==0)).sum(axis=1),(weights*(y==0)).sum(axis=1))
  for m,(only,tiny,hit) in mask.items():
   ans[m+'_tiny_only']=rat((weights*pick*only).sum(axis=1),(weights*only).sum(axis=1))
   ans[m+'_tiny_joint']=rat((weights*pick*hit).sum(axis=1),(weights*tiny).sum(axis=1))
  return ans
 obs={};thresholds={};curves={}
 rank=math.ceil(.95*n1)
 w=np.zeros((nr,len(y)),dtype=int);rng=np.random.default_rng(seed)
 for l in [0,1]:
  ix=np.flatnonzero(y==l)
  w[:,ix]=rng.multinomial(len(ix),np.ones(len(ix))/len(ix),size=nr)
 for col in [0,3]:
  x=s[:,col];p=x[y==1];neg=x[y==0]
  t=sorted(p,reverse=True)[rank-1];pick=x>=t
  xx=p[:,None]-neg[None,:]
  auc=float(((xx>0)+.5*(xx==0)).mean())
  # average precision independently via each unique positive threshold and its whole tie group
  ap=0
  for tt in np.unique(p):
   pp=int((p>=tt).sum());nn=int((neg>=tt).sum());ap+=float((p==tt).sum())/n1*pp/(pp+nn)
  curves[col]={'auc':auc,'ap':ap,'tp':int((pick&(y==1)).sum()),'fp':int((pick&(y==0)).sum()),'t':float(t)}
  obs[col]=measure(pick[None,:],np.ones((1,len(y)),dtype=int))
  # For each draw independently select kth positive score by weighted empirical order statistic
  pi=np.flatnonzero(y==1);pi=pi[np.argsort(x[pi])[::-1]]
  k=(np.cumsum(w[:,pi],axis=1)>=rank).argmax(axis=1)
  dt=x[pi[k]]
  u[col]=measure(x[None,:]>=dt[:,None],w)
 for k in keys:
  points[k].append(float((obs[3][k]-obs[0][k])[0]));draws[k].append(u[3][k]-u[0][k])
 out.append({'category':c,'D0':curves[0],'D3':curves[3],'normal':n0,'abnormal':n1})
metrics={}
for k in keys:
 v=np.mean(np.stack(draws[k]),axis=0);q=v[np.isfinite(v)];pt=np.mean(points[k])
 metrics[k]={'point':float(pt) if np.isfinite(pt) else None,'low':float(np.quantile(q,.025)) if len(q) else None,'high':float(np.quantile(q,.975)) if len(q) else None,'undefined':int(nr-len(q)),'positive_classes':sum(x>0 for x in points[k]),'negative_classes':sum(x<0 for x in points[k]),'equal_classes':sum(x==0 for x in points[k])}
print(json.dumps({'normal':nrm,'abnormal':abn,'normal_alerts':alarms,'normal_pixels':totpix,'normal_hot_pixels':pix,'H_empty':emptyH,'N_empty':emptyN,'metrics':metrics,'class_curves':out},allow_nan=False))

