from pathlib import Path
import copy
import yaml
ROOT=Path(__file__).resolve().parents[2]

def merge(dst,src):
    for k,v in src.items():
        if isinstance(v,dict) and isinstance(dst.get(k),dict): merge(dst[k],v)
        else: dst[k]=copy.deepcopy(v)
    return dst

def read(path): return yaml.safe_load(Path(path).read_text())

def load(config=None,variant="A0",overrides=None):
    c=read(ROOT/"configs/base.yaml")
    v=read(ROOT/"configs/experiments.yaml")
    abl=read(ROOT/"configs/ablations.yaml")
    v.update({k:dict(v["A3"],**vv) for k,vv in abl.items()})
    if variant and variant.startswith("K"):
        e=read(ROOT/"configs/enhanced.yaml");k=read(ROOT/"configs/next.yaml")
        merge(c,e["common"]);merge(c,k["common"])
        if variant.startswith("KP"):
            k=read(ROOT/"configs/kt3_plus.yaml")
            merge(c,k["common"])
        if config:merge(c,read(config))
        if variant not in k["variants"]:raise ValueError(f"unknown variant {variant}")
        vv=k["variants"][variant]
        merge(c["model"],v[vv["base"]]);merge(c["model"],vv.get("model",{}));merge(c["train"],vv.get("train",{}));merge(c["data"],vv.get("data",{}))
    elif variant and variant.startswith("H"):
        e=read(ROOT/"configs/enhanced.yaml")
        merge(c,e["common"])
        if config: merge(c,read(config))
        if variant.startswith("HB") and variant[1:] in v:
            merge(c["model"],v[variant[1:]])
        elif variant in e["variants"]:
            merge(c["model"],v["A"+variant[1]] if variant in ("H0","H1","H2","H3") else v["A3"])
            merge(c["model"],e["variants"][variant])
        else: raise ValueError(f"unknown variant {variant}")
    else:
        if config: merge(c,read(config))
        if variant not in ("custom",None):
            if variant not in v: raise ValueError(f"unknown variant {variant}")
            merge(c["model"],v[variant])
    for key,val in (overrides or {}).items():
        if val is None: continue
        group,k=key.split("."); c[group][k]=val
    validate(c)
    return c

def validate(c):
    m,d=c["model"],c["data"]
    if m["dim"]%m["heads"]: raise ValueError("dim divisible by heads")
    if d["template_size"]%m["patch"] or d["search_size"]%m["patch"]: raise ValueError("crop sizes divisible by patch")
    if m["history"]!=d["history"] or d["history"]<1: raise ValueError("history mismatch")
    if m["object"] not in ("response","box","latent","residual","trajectory","points"): raise ValueError("invalid object")
    if m["mode"] not in ("direct","diffusion","prior","refine"): raise ValueError("invalid mode")
    if m.get("framework","ddim") not in ("ddim","flow") or m.get("prediction","x0") not in ("x0","eps","v"): raise ValueError("invalid diffusion objective")
    if m.get("framework","ddim")=="flow" and m.get("prediction")!="v": raise ValueError("flow requires velocity")
    if m["mode"]!="diffusion" and (m.get("framework","ddim")!="ddim" or m.get("prediction","x0")!="x0"): raise ValueError("direct/prior use x0")
    if m["mode"]=="prior" and m["object"]!="response": raise ValueError("prior only supported for response")
    if d["max_bands"]<1 or m["candidates"]<1 or m["layers"]<1: raise ValueError("invalid dimensions")
    if not 1<=c["eval"]["nfe"]<=m["diff_steps"]: raise ValueError("invalid nfe")
    if m.get("encoder","legacy") not in ("legacy","enhanced") or m.get("localization","field") not in ("field","offset"): raise ValueError("invalid encoder/localization")
    if d.get("clip_len",1)<1 or d.get("clip_span",12)<d.get("clip_len",1): raise ValueError("invalid clip length/span")
    if d.get("search_crop_mode", "past_gt") not in ("past_gt", "gt_jitter"): raise ValueError("invalid search_crop_mode")
    if d.get("search_crop_mode", "past_gt") == "gt_jitter":
        if d.get("search_center_jitter", 0) <= 0 or d.get("search_scale_jitter", 0) < 0:
            raise ValueError("gt_jitter requires positive center jitter and nonnegative log-scale jitter")
    if not 0<=d.get("band_dropout",0)<1 or not 0<=d.get("flip_prob",0)<=1 or d.get("spectral_gain",0)<0: raise ValueError("invalid augmentation")
    if c["train"].get("sampling","uniform") not in ("uniform","domain_balanced"):raise ValueError("invalid training sampler")
    if min(c["train"]["save_every"],c["train"]["epochs"],c["train"]["batch_size"])<1:raise ValueError("invalid save interval, epochs or batch size")
    if c["train"].get("grad_accum",1)<1: raise ValueError("invalid grad_accum")
    if m.get("encoder")=="enhanced":
        if m["cross_depth"]<1 or m["visual_tokens"]<0 or m["spectral_groups"]<1 or m["experts"]<0: raise ValueError("invalid enhanced dimensions")
        if m["experts"] and (not m["group_fusion"] or not 1<=m["expert_topk"]<=m["experts"]): raise ValueError("invalid expert routing")
        if m.get("spectral_ssm") or m.get("temporal_ssm") or m.get("use_history"): raise ValueError("legacy encoder SSM options not supported with enhanced encoder")
        if m["rgb_prior"] and (m["prior_dim"]%m["prior_heads"] or any(d[k]%m["prior_patch"] for k in ("search_size","template_size"))): raise ValueError("invalid spatial prior shape")
    if m.get("decoder_style","legacy") not in ("legacy","layerwise") or m.get("temporal_kind","attention") not in ("attention","ssm"):raise ValueError("invalid decoder/temporal kind")
    if m.get("scan_order")=="axial" and m.get("decoder_style")!="layerwise":raise ValueError("axial requires layerwise decoder")
    if m.get("decoder_style")=="layerwise" and m.get("condition_mode")=="token":raise ValueError("token prefix incompatible with layerwise spatial mapping")
    if m.get("self_condition") and (m["mode"]!="diffusion" or m.get("framework")!="ddim" or not 0<=m.get("self_condition_prob",.5)<=1):raise ValueError("self conditioning requires DDIM")
    if m["mode"]=="refine" and (m["object"]!="response" or not 1<=m.get("refine_steps",4)<=m["diff_steps"]):raise ValueError("refine supports response and positive trained budget")
    if not 0<=d.get("contiguous_prob",0)<=1:raise ValueError("invalid contiguous sampling probability")
    if m.get("enhanced_spectral_ssm") and m.get("encoder")!="enhanced":raise ValueError("spectral SSM requires enhanced encoder")
    if m.get("temporal_kind")=="ssm" and (m.get("encoder")!="enhanced" or m.get("visual_tokens",0)<1 or min(m.get("temporal_expand",1),m.get("temporal_d_state",8),m.get("temporal_d_conv",3))<1):raise ValueError("invalid streaming SSM")
    if m.get("group_prompts") and (m.get("encoder")!="enhanced" or not m.get("group_fusion")):
        raise ValueError("group prompts require enhanced soft grouping")
    if m.get("temporal_group") and (m.get("encoder")!="enhanced" or not m.get("group_fusion") or m.get("temporal_kind")!="ssm" or m["visual_tokens"]!=m["spectral_groups"]):
        raise ValueError("group-aware SSM requires one visual slot per spectral group")
    if m.get("temporal_current_read") and (m.get("temporal_kind")!="ssm" or m.get("visual_tokens",0)<1):
        raise ValueError("current read requires streaming SSM")
    if m.get("response_style","legacy") not in ("legacy","local") or (m.get("response_style")=="local" and (m["object"]!="response" or m["localization"]!="offset" or m.get("prediction")!="x0" or m.get("framework")!="ddim")):
        raise ValueError("local response requires dense x0 DDIM offset representation")
    if m.get("decoder_ffn","standard") not in ("standard","local_gated") or (m.get("decoder_ffn")=="local_gated" and (m.get("decoder_style")!="layerwise" or m["object"] not in ("response","residual"))):
        raise ValueError("local gated FFN requires dense layerwise decoder")
    if m.get("decoder_condition_cache") and (m.get("decoder_style")!="layerwise" or m["object"] not in ("response","residual")):
        raise ValueError("decoder condition cache requires dense layerwise decoder")
    if m.get("template_cache") and m["encoder"]!="enhanced":
        raise ValueError("template cache requires enhanced encoder")
    if not 0<=m.get("diffusion_grid_prob",0)<=1 or (m.get("diffusion_grid_prob",0)>0 and not 1<=m.get("diffusion_train_nfe",4)<=m["diff_steps"]):
        raise ValueError("invalid mixed diffusion timestep schedule")
    taps=m.get("prior_taps",[])
    if taps and (not m.get("rgb_prior") or len(taps)!=m.get("cross_depth") or sorted(set(taps))!=taps or min(taps)<0 or max(taps)>=m["prior_depth"]):
        raise ValueError("prior taps must be sorted unique valid layer IDs, one per cross layer")
    return c
