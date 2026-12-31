"""TASK-025C offline CSEM grayscale adapter and variable-light #73 kernel.
No download, no hub calls other than the previously frozen local model loader.
"""
from pathlib import Path
import numpy as np
from PIL import Image
PHASES=('O','H','V','D')


def _need(ok, msg):
    if not ok:
        raise ValueError(msg)




def frame_gray(path):
    """Strict eight-bit gray input, grayscale copy before historical resize."""
    with Image.open(Path(path)) as im:
        _need(im.format=='PNG' and im.size==(512,512),'wrong CSEM frame codec/size')
        a = np.asarray(im)
        if im.mode=='LA':
            _need((a[...,1]==255).all(),'unverified alpha in source frame')
            a=a[...,0]
        _need(a.dtype == np.uint8 and a.ndim in (2,3), 'unverified gray intensity scale')
        if a.ndim == 3:
            _need(a.shape[2] == 3 and np.array_equal(a[:,:,0],a[:,:,1])
                  and np.array_equal(a[:,:,1],a[:,:,2]), 'non-gray channels')
            a = a[:,:,0]
        _need(a.ndim == 2 and min(a.shape) > 1, 'invalid native gray shape')
        # identical bilinear 8-bit RGB resize; no intensity fitting, no clipping
        y = Image.fromarray(np.repeat(a[:,:,None],3,axis=2),'RGB')
        return np.ascontiguousarray(np.asarray(y.resize((448,448),Image.Resampling.BILINEAR)).transpose(2,0,1))


def encode_phase(net, frames, phase, chunk=8, device='cuda'):
    """Encode NxL frames with frozen block8 normalization and half storage."""
    from .method import patch_tokens, spec
    z=np.asarray(frames)
    _need(z.ndim == 5 and z.shape[2:] == (3,448,448) and z.dtype == np.uint8
          and len(z)>0 and z.shape[1] in (4,6,8,10,12) and chunk>0 and phase in PHASES,'encode shape/phase')
    flat=z.reshape(-1,3,448,448)
    out=np.concatenate([patch_tokens(net,flat[k:k+chunk],phase,device=device)
                        for k in range(0,len(flat),chunk)])
    return out.reshape(*z.shape[:2],*spec(phase),384)


