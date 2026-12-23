"""Native-band decoding and explicit sensor metadata."""
import numpy as np
from PIL import Image
import torch
from typing import NamedTuple


class DecodedFrame(NamedTuple):
    cube: torch.Tensor
    fc_rgb: torch.Tensor
    band_mask: torch.Tensor
    band_meta: torch.Tensor

def decode(s, i, max_bands=None):
    p=s["paths"][i]; ext=p.suffix.lower()
    if ext==".npy": a=np.load(p,allow_pickle=False)
    elif ext==".npz":
        with np.load(p,allow_pickle=False) as z: a=z[s["array_key"]]
    elif ext==".mat":
        from scipy.io import loadmat
        a=loadmat(p)[s["array_key"]]
    elif ext in (".tif",".tiff") and s["layout"]!="mosaic":
        import tifffile
        a=tifffile.imread(p)
    else:
        with Image.open(p) as im: a=np.array(im)
    layout=s["layout"]
    if layout=="CHW": a=np.moveaxis(a,0,-1)
    elif layout=="mosaic":
        if a.ndim!=2: raise ValueError("mosaic must be 2D")
        rows,cols=s["mosaic_shape"]
        if a.shape[0]%rows or a.shape[1]%cols: raise ValueError("mosaic size not divisible")
        # band_order is explicit sensor pixel offsets in desired output order.
        order=s["band_order"]
        if not order or len(set(map(tuple,order)))!=len(order) or any(not (0<=r<rows and 0<=c<cols) for r,c in order): raise ValueError("invalid band_order")
        a=np.stack([a[r::rows,c::cols] for r,c in order],-1)
    elif layout!="HWC": raise ValueError(f"unsupported layout: {layout}")
    if a.ndim!=3: raise ValueError(f"{p}: expected HWC cube")
    c=a.shape[2]
    if not 0<c or (max_bands is not None and c>max_bands):
        raise ValueError(f"{p}: {c} bands exceed max_bands={max_bands}")
    wave=s.get("wavelengths_nm")
    if wave is None:
        # Relative band indices are explicitly marked as not physical wavelengths.
        pos=np.linspace(0,1,c,dtype=np.float32)
        known=np.zeros(c,np.float32)
    else:
        if len(wave)!=c or not np.isfinite(wave).all(): raise ValueError("bad wavelengths_nm")
        pos=np.asarray(wave,np.float32)/1000.
        known=np.ones(c,np.float32)
    mask=np.asarray(s.get("valid_bands",[True]*c),bool)
    if mask.shape!=(c,) or not mask.any(): raise ValueError("invalid valid_bands")
    a=(a.astype(np.float32)-float(s.get("value_offset",0)))/float(s["value_scale"])
    if not np.isfinite(a[...,mask]).all(): raise ValueError(f"{p}: nonfinite valid band")
    a=np.moveaxis(a,-1,0)
    bands=c if max_bands is None else max_bands
    cube=np.zeros((bands,*a.shape[1:]),np.float32); cube[:c]=a
    m=np.zeros(bands,bool); m[:c]=mask; cube[~m]=0
    w=np.zeros((bands,2),np.float32); w[:c]=np.stack([pos,known],-1)
    return torch.from_numpy(cube),torch.from_numpy(m),torch.from_numpy(w)


def decode_paired(s, i):
    """Decode a native mosaic and its indexed official FalseColor observation."""
    import cv2
    cube, mask, meta = decode(s, i, None)
    if "fc_paths" not in s or len(s["fc_paths"]) != len(s["paths"]):
        raise ValueError(f"{s['id']}: missing indexed FalseColor paths")
    path = s["fc_paths"][i]
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None or bgr.ndim != 3 or bgr.shape[2] != 3:
        raise ValueError(f"{s['id']}: unreadable FalseColor {path}")
    if bgr.shape[:2] != tuple(cube.shape[-2:]):
        raise ValueError(f"{s['id']}: raw/FalseColor grid mismatch {path}")
    fc = torch.from_numpy(np.ascontiguousarray(bgr[:, :, ::-1].transpose(2, 0, 1))).float().div_(255.)
    return DecodedFrame(cube, fc, mask, meta)

