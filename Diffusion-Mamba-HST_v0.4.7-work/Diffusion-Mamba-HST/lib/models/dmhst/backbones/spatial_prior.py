"""Optional frozen plain ViT spatial prior. Load explicit local timm-format weights.
No network access; no checkpoints bundled. Only standard ViT qkv/MLP blocks supported."""
import re
import torch
from torch import nn
import torch.nn.functional as F

class PlainViTBlock(nn.Module):
    def __init__(self,d,heads):
        super().__init__();self.norm1=nn.LayerNorm(d,eps=1e-6);self.norm2=nn.LayerNorm(d,eps=1e-6)
        self.attn=nn.MultiheadAttention(d,heads,batch_first=True)
        self.mlp=nn.Sequential(nn.Linear(d,4*d),nn.GELU(),nn.Linear(4*d,d))
    def forward(self,x):
        q=self.norm1(x);x=x+self.attn(q,q,q,need_weights=False)[0];return x+self.mlp(self.norm2(x))

class SpatialPrior(nn.Module):
    def __init__(self,c):
        super().__init__();d=c["prior_dim"];p=c["prior_patch"];n=c["prior_grid"]
        self.patch=nn.Conv2d(3,d,p,stride=p)
        self.cls=nn.Parameter(torch.zeros(1,1,d));self.pos=nn.Parameter(torch.zeros(1,1+n*n,d))
        self.blocks=nn.ModuleList([PlainViTBlock(d,c["prior_heads"]) for _ in range(c["prior_depth"])])
        self.norm=nn.LayerNorm(d,eps=1e-6);self.grid=n;self.p=p
        self.taps=tuple(c.get("prior_taps",[]))
        if self.taps:
            self.projector=nn.ModuleList([nn.Sequential(nn.LayerNorm(d),nn.Linear(d,c["dim"])) for _ in self.taps])
        else:self.projector=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,c["dim"]))
        for name,par in self.named_parameters():
            if not name.startswith("projector."):par.requires_grad_(False)
        self.register_buffer("loaded",torch.tensor(False),persistent=True)
    @torch.no_grad()
    def load_local(self,path):
        obj=torch.load(path,map_location="cpu",weights_only=True)
        for key in ("state_dict","model","net"):
            if isinstance(obj,dict) and isinstance(obj.get(key),dict): obj=obj[key];break
        if not isinstance(obj,dict):raise ValueError("expected state dictionary")
        src={k.removeprefix("module.").removeprefix("backbone."):v for k,v in obj.items()}
        mapping={"patch.weight":"patch_embed.proj.weight","patch.bias":"patch_embed.proj.bias",
                 "cls":"cls_token","pos":"pos_embed","norm.weight":"norm.weight","norm.bias":"norm.bias"}
        for i in range(len(self.blocks)):
            for k,v in {"norm1.weight":"norm1.weight","norm1.bias":"norm1.bias","norm2.weight":"norm2.weight","norm2.bias":"norm2.bias",
                        "attn.in_proj_weight":"attn.qkv.weight","attn.in_proj_bias":"attn.qkv.bias","attn.out_proj.weight":"attn.proj.weight","attn.out_proj.bias":"attn.proj.bias",
                        "mlp.0.weight":"mlp.fc1.weight","mlp.0.bias":"mlp.fc1.bias","mlp.2.weight":"mlp.fc2.weight","mlp.2.bias":"mlp.fc2.bias"}.items():mapping[f"blocks.{i}.{k}"]=f"blocks.{i}.{v}"
        layer_ids={int(m.group(1)) for k in src if (m:=re.match(r"blocks\.(\d+)\.",k))}
        if layer_ids!=set(range(len(self.blocks))):raise ValueError("prior checkpoint block count mismatch")
        own=self.state_dict()
        for target,key in mapping.items():
            if key not in src or not torch.is_tensor(src[key]):raise ValueError("missing prior key "+key)
            if src[key].shape!=own[target].shape:raise ValueError(f"shape mismatch {key}: {src[key].shape} vs {own[target].shape}")
            if not torch.isfinite(src[key]).all():raise ValueError("nonfinite prior tensor "+key)
        for target,key in mapping.items():own[target].copy_(src[key])
        self.loaded.fill_(True)
    @staticmethod
    def proxy(x,mask,wave):
        # Soft relative-band virtual color, never a claim of calibrated true RGB.
        v=wave[...,0].masked_fill(~mask,0)
        lo=v.masked_fill(~mask,float("inf")).amin(1,keepdim=True);hi=v.masked_fill(~mask,float("-inf")).amax(1,keepdim=True)
        r=(v-lo)/(hi-lo).clamp_min(1e-6)
        cent=x.new_tensor([.85,.5,.15])
        logits=-((r[:,:,None]-cent[None,None])/.22).square()
        w=logits.masked_fill(~mask[:,:,None],torch.finfo(logits.dtype).min).softmax(1).to(x)
        rgb=torch.einsum("bcr,bchw->brhw",w,x.masked_fill(~mask[:,:,None,None],0)).clamp(0,1)
        return (rgb-x.new_tensor([.485,.456,.406])[None,:,None,None])/x.new_tensor([.229,.224,.225])[None,:,None,None]
    def forward(self,x,mask,wave,h,w):
        if not bool(self.loaded):raise RuntimeError("RGB prior enabled but no valid local pretrained weights loaded")
        if x.shape[-2]%self.p or x.shape[-1]%self.p:raise ValueError("input sizes must divide prior patch")
        with torch.no_grad():
            y=self.patch(self.proxy(x,mask,wave));b,d,ph,pw=y.shape
            pos=self.pos[:,1:].transpose(1,2).reshape(1,d,self.grid,self.grid)
            pos=F.interpolate(pos,(ph,pw),mode="bicubic",align_corners=False).flatten(2).transpose(1,2)
            y=torch.cat([self.cls.expand(b,-1,-1)+self.pos[:,:1],y.flatten(2).transpose(1,2)+pos],1)
            features=[]
            def align(y):
                y=y[:,1:].transpose(1,2).reshape(b,d,ph,pw)
                return F.interpolate(y,(h,w),mode="bilinear",align_corners=False).flatten(2).transpose(1,2)
            for i,block in enumerate(self.blocks):
                y=block(y)
                if i in self.taps:features.append(align(self.norm(y) if i==len(self.blocks)-1 else y))
            if not self.taps:y=align(self.norm(y))
        if self.taps:return [proj(feat) for proj,feat in zip(self.projector,features)]
        return self.projector(y)
