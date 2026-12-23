"""Shared model factory for train, test and diagnostics."""
import torch
from .dmhst import Tracker, BoxCodec

def make_model(c,codec_path=None,codec_state=None,prior_path=None):
    codec=None
    if c["model"]["object"]=="latent":
        codec=BoxCodec(c["model"]["candidates"],c["model"]["latent_dim"])
        if codec_state is not None: codec.load_state_dict(codec_state)
        elif codec_path is not None:
            ck=torch.load(codec_path,map_location="cpu",weights_only=True)
            codec.load_state_dict(ck["codec"])
        else: raise ValueError("Use fit_codec.py on train split and pass --codec")
    model_cfg=(dict(c["model"],max_bands=c["data"]["max_bands"],
                    template_size=c["data"]["template_size"],
                    search_size=c["data"]["search_size"])
               if c["model"].get("backbone_kind")=="kpf4_dssab" else c["model"])
    model=Tracker(model_cfg,codec)
    if c["model"].get("backbone_kind")=="kpf4_dssab":
        if prior_path:
            model.pretrain_report=model.conditioner.vit.load_local(prior_path)
    elif prior_path:
        if not c["model"].get("rgb_prior"): raise ValueError("prior weights supplied to a disabled branch")
        model.conditioner.prior.load_local(prior_path)
    return model

