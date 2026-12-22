"""Frozen train-only box latent codec."""
import torch
from torch import nn
import torch.nn.functional as F

class BoxCodec(nn.Module):
    """Learned localization latent; fit on TRAIN only and freeze before latent diffusion."""
    def __init__(self,n,z):
        super().__init__(); self.n=n; self.z=z
        self.enc=nn.Sequential(nn.Linear(4,64),nn.GELU(),nn.Linear(64,n*z),nn.Tanh())
        self.dec=nn.Sequential(nn.Linear(n*z,64),nn.GELU(),nn.Linear(64,4),nn.Sigmoid())
    def encode(self,b): return self.enc(b).reshape(len(b),self.n,self.z)
    def decode(self,z): return self.dec(z.flatten(1))

