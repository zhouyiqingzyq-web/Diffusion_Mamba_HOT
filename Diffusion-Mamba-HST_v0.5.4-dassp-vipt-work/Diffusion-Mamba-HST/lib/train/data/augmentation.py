"""Clip-synchronized spectral and spatial transformations."""
import numpy as np
import torch

def augment_clip(frames,c,rng=None):
    # Shared spectral/spatial transform across template and all ordered search frames.
    zmask=frames[0]["zm"].clone()
    if rng is None: rng=np.random
    if c.get("band_dropout",0):
        keep=torch.from_numpy(rng.rand(len(zmask))>=c["band_dropout"]) & zmask
        if not keep.any(): keep[int(rng.choice(torch.where(zmask)[0].numpy()))]=True
    else: keep=zmask
    gain=torch.from_numpy(np.exp(rng.normal(0,c["spectral_gain"],len(zmask))).astype(np.float32)) if c.get("spectral_gain",0) else None
    flip=bool(c.get("flip_prob",0) and rng.rand()<c["flip_prob"])
    for frame in frames:
        for k in ("z","x"):
            if c.get("band_dropout",0):
                mask=frame[k+"m"] & keep
                if not mask.any(): mask=frame[k+"m"].clone()
                frame[k+"m"]=mask
                frame[k]=frame[k].masked_fill(~mask[:,None,None],0)
            if gain is not None: frame[k]=frame[k]*gain[:,None,None]
            if flip: frame[k]=frame[k].flip(-1)
        if flip:
            frame["target"][0]=1-frame["target"][0]
            frame["hist"][frame["hm"],0]=1-frame["hist"][frame["hm"],0]
    return frames

