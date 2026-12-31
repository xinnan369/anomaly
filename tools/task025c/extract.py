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




def png_frame_header(path, *, allow_rgba_fixture=False):
    """Verify original PNG header, not the lossy dtype selected internally by Pillow."""
    import struct,zlib
    with Path(path).open('rb') as f: h=f.read(33)
    _need(len(h)==33 and h[:8]==bytes.fromhex('89504e470d0a1a0a') and
          int.from_bytes(h[8:12],'big')==13 and h[12:16]==b'IHDR' and
          zlib.crc32(h[12:29])==int.from_bytes(h[29:33],'big'),'wrong CSEM frame header or CRC')
    x,y,d,c,comp,flt,interlace=struct.unpack('>IIBBBBB',h[16:29])
    modes={0:'L',2:'RGB'}
    if allow_rgba_fixture: modes[6]='RGBA'  # author's documented RGBA conversion; not admitted for real inputs
    _need((x,y)==(512,512) and d==8 and c in modes and comp==flt==0 and interlace in (0,1),
          'unsupported source PNG dimensions, bit depth or color type')
    return modes[c]


def source_gray(path, *, allow_rgba_fixture=False):
    """Author's one-channel input conversion on admitted 8-bit source containers."""
    mode=png_frame_header(path,allow_rgba_fixture=allow_rgba_fixture)
    with Image.open(Path(path)) as im:
        _need(im.format=='PNG' and im.size==(512,512) and im.mode==mode,'source PNG decoding mismatch')
        a=np.asarray(im if mode=='L' else im.convert('L'))  # exactly the author's Pillow operation
        _need(a.dtype==np.uint8 and a.shape==(512,512),'unsupported native intensity scale')
        return a


def frame_gray(path):
    """Copy official native grayscale into three channels before the unchanged bilinear resize."""
    a=source_gray(path)
    y=Image.fromarray(np.repeat(a[:,:,None],3,axis=2),'RGB')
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


