"""Crop geometry shared by training and online tracking."""
import numpy as np
import torch
import torch.nn.functional as F

def xywh_to_cxcywh(b):
    b=np.asarray(b,np.float32).copy(); b[:2]+=b[2:]/2; return b

def crop_spec(box,factor):
    b=xywh_to_cxcywh(box)
    side=max(float(np.sqrt(max(b[2]*b[3],1))*factor),2.)
    return np.array([b[0]-side/2,b[1]-side/2,side],np.float32)

def crop_spec_kpf4(box, factor):
    """KPF4 continuous crop origin with a ceil-quantized square side."""
    b = xywh_to_cxcywh(box)
    side = max(2, int(np.ceil(np.sqrt(float(b[2] * b[3])) * factor)))
    return np.array([b[0] - side / 2, b[1] - side / 2, side], np.float32)

def crop(cube, spec, out_size):
    _,h,w=cube.shape
    l,t,side=map(float,spec)
    a=(torch.arange(out_size,dtype=torch.float32)+.5)/out_size
    yy,xx=torch.meshgrid(a,a,indexing="ij")
    grid=torch.stack([(l+xx*side)*2/w-1,(t+yy*side)*2/h-1],-1)
    return F.grid_sample(cube[None],grid[None],mode="bilinear",padding_mode="zeros",align_corners=False)[0]

def crop_falsecolor(fc, spec, out_size):
    """Shared RGB crop with ImageNet normalization and zero normalized padding."""
    if fc.shape[0] != 3:
        raise ValueError("FalseColor requires RGB channels")
    sampled = crop(fc, spec, out_size)
    mean = sampled.new_tensor([.485, .456, .406])[:, None, None]
    std = sampled.new_tensor([.229, .224, .225])[:, None, None]
    normalized = (sampled - mean) / std
    padding = spatial_padding_mask(fc.shape[-2:], spec, out_size)
    return normalized.masked_fill(padding[None], 0)

def spatial_padding_mask(image_hw, spec, out_size):
    """Audit the same output-pixel centers as ``crop``; True means padding.

    This is a sidecar geometry diagnostic. KPF3 keeps the existing dense
    supervision and does not pass this mask to the model or suppress peaks.
    """
    h,w=map(float,image_hw)
    l,t,side=map(float,spec)
    if min(h,w,side)<=0 or not np.isfinite([h,w,l,t,side]).all():
        raise ValueError("invalid spatial padding geometry")
    a=(torch.arange(out_size,dtype=torch.float32)+.5)/out_size
    yy,xx=torch.meshgrid(a,a,indexing="ij")
    px=l+xx*side;py=t+yy*side
    return (px<0)|(px>=w)|(py<0)|(py>=h)

def to_crop(box,spec):
    b=xywh_to_cxcywh(box); b[:2]=(b[:2]-spec[:2])/spec[2]; b[2:]/=spec[2]
    return b

def from_crop(b,spec):
    b=np.asarray(b,np.float32).copy(); b[:2]=b[:2]*spec[2]+spec[:2]; b[2:]*=spec[2]; b[:2]-=b[2:]/2
    return b

def history_tensor(boxes,spec,n):
    # Right-aligned observed boxes only. Leading padding explicitly masked.
    x=np.zeros((n,4),np.float32); m=np.zeros(n,bool)
    boxes=list(boxes)[-n:]
    if boxes:
        x[-len(boxes):]=np.stack([to_crop(b,spec) for b in boxes]); m[-len(boxes):]=True
    return torch.from_numpy(x),torch.from_numpy(m)

