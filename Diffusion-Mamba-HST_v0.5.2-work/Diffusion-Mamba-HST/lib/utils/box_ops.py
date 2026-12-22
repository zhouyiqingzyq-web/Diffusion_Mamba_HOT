"""Tracking geometry and masked reductions."""
import torch

def grid_xy(h,w,device):
    y,x=torch.meshgrid((torch.arange(h,device=device)+.5)/h,(torch.arange(w,device=device)+.5)/w,indexing="ij")
    return torch.stack([x,y],-1).reshape(1,h*w,2)

def iou_xywh(a,b):
    al=a[...,:2]-a[...,2:]/2; ar=a[...,:2]+a[...,2:]/2
    bl=b[...,:2]-b[...,2:]/2; br=b[...,:2]+b[...,2:]/2
    inter=(torch.minimum(ar,br)-torch.maximum(al,bl)).clamp_min(0).prod(-1)
    union=a[...,2:].clamp_min(0).prod(-1)+b[...,2:].clamp_min(0).prod(-1)-inter
    return inter/union.clamp_min(1e-6)

def giou_xywh(a,b):
    al=a[...,:2]-a[...,2:]/2; ar=a[...,:2]+a[...,2:]/2
    bl=b[...,:2]-b[...,2:]/2; br=b[...,:2]+b[...,2:]/2
    inter=(torch.minimum(ar,br)-torch.maximum(al,bl)).clamp_min(0).prod(-1)
    union=a[...,2:].clamp_min(0).prod(-1)+b[...,2:].clamp_min(0).prod(-1)-inter
    enclosing=(torch.maximum(ar,br)-torch.minimum(al,bl)).clamp_min(0).prod(-1)
    return inter/union.clamp_min(1e-6)-(enclosing-union)/enclosing.clamp_min(1e-6)

def box_to_points(box):
    """Canonical center and left/top/right/bottom edge midpoints (normalized crop).
    Points can lie outside [0,1]; subtract .5 maps [-.5,1.5] into [-1,1].
    """
    x,y,w,h=box.unbind(-1)
    return torch.stack([torch.stack([x,y],-1),torch.stack([x-w/2,y],-1),torch.stack([x,y-h/2],-1),
                        torch.stack([x+w/2,y],-1),torch.stack([x,y+h/2],-1)],-2)-.5

def points_to_box(p):
    p=p+.5
    center=(p[:,0]+torch.stack([(p[:,1,0]+p[:,3,0])/2,(p[:,2,1]+p[:,4,1])/2],-1))*.5
    wh=torch.stack([(p[:,3,0]-p[:,1,0]).abs(),(p[:,4,1]-p[:,2,1]).abs()],-1)
    return torch.cat([center,wh],-1)

def masked_mean(x,m):
    m=m.to(x.dtype)
    while m.ndim<x.ndim: m=m.unsqueeze(-1)
    m=m.expand_as(x)
    return (x*m).sum()/m.sum().clamp_min(1)

