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

def crop(cube, spec, out_size):
    _,h,w=cube.shape
    l,t,side=map(float,spec)
    a=(torch.arange(out_size,dtype=torch.float32)+.5)/out_size
    yy,xx=torch.meshgrid(a,a,indexing="ij")
    grid=torch.stack([(l+xx*side)*2/w-1,(t+yy*side)*2/h-1],-1)
    return F.grid_sample(cube[None],grid[None],mode="bilinear",padding_mode="zeros",align_corners=False)[0]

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

