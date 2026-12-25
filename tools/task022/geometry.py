"""Portable FP32 lift and FP64 group interpolation, following TASK-014 operation order."""
import numpy as np
PHASES=((0,0),(1,0),(0,1),(1,1))
def lift(a):
    b=np.empty((*a.shape[:-2],63,63),dtype=a.dtype)
    b[...,::2,::2]=a
    b[...,::2,1::2]=(a[...,1:]+a[...,:-1])*.5
    b[...,1::2,:]=(b[...,:-1:2,:]+b[...,2::2,:])*.5
    return b
def interpolate(a,x,y):
    def blend(b,u,axis):
        u=u.clip(0,b.shape[axis]-1);i=np.floor(u).astype(int);t=(u-i).astype(b.dtype)
        if axis==-2:t=t[:,None]
        return b.take(i,axis)*(1-t)+b.take(np.minimum(i+1,b.shape[axis]-1),axis)*t
    return blend(blend(a,x,-1),y,-2)
def transfer(a,b):
    if a.shape!=b.shape or not(np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("invalid P12 inputs")
    p=np.lexsort((a.ravel(),b.ravel()))
    r=np.empty(a.size,dtype=a.dtype);r[p]=np.sort(a,axis=None)
    return r.reshape(a.shape)
