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

def resolve_variant(config=None, variant=None):
    """Use the experiment declaration unless the caller explicitly selects a variant."""
    declared = read(config).get("variant") if config else None
    if variant is not None and declared is not None and variant != declared:
        raise ValueError(f"CLI variant {variant} disagrees with experiment variant {declared}")
    result = variant or declared
    if result is None:
        raise ValueError("specify --variant or an experiment YAML declaring variant")
    return result

def _strict_keys(source, template, prefix=""):
    if not isinstance(source,dict): raise ValueError(f"configuration {prefix or 'root'} must be a mapping")
    for key,value in source.items():
        if key not in template:raise ValueError(f"unknown KPF3 configuration key {prefix}{key}")
        if isinstance(template[key],dict):_strict_keys(value,template[key],f"{prefix}{key}.")

def load(config=None,variant="A0",overrides=None):
    c=read(ROOT/"configs/base.yaml")
    v=read(ROOT/"configs/experiments.yaml")
    abl=read(ROOT/"configs/ablations.yaml")
    v.update({k:dict(v["A3"],**vv) for k,vv in abl.items()})
    if variant in ("KPF3", "KPF4"):
        merge(c,read(ROOT/"configs/enhanced.yaml")["common"])
        merge(c,read(ROOT/"configs/next.yaml")["common"])
        merge(c,read(ROOT/"configs/kt3_plus.yaml")["common"])
        merge(c["model"],v["A3"])
        c["model"].update(backbone_kind="hierarchical_joint" if variant=="KPF3" else "kpf4_dssab",stem_dims=[32,64,128],
                          stem_depths=[2,2],decoder_memory_pool=[2,2])
        c["data"].update(search_crop_mode="gt_jitter",search_center_jitter=1.0,
                         search_scale_jitter=0.1)
        if variant=="KPF4":
            c["train"]["vit_lr"]=1e-5
            c["data"]["sampling_protocol"]="kpf4_causal_all_anchors"
            c["model"]["vit_source"]="mae"
        canonical=ROOT/f"experiments/dmhst/hot2023/{variant.lower()}.yaml"
        for path in (canonical,config) if config and Path(config).resolve()!=canonical.resolve() else (canonical,):
            recipe=read(path)
            if not isinstance(recipe,dict) or recipe.pop("variant",None)!=variant:
                raise ValueError(f"{variant} requires a recipe declaring variant: {variant}")
            _strict_keys(recipe,c)
            merge(c,recipe)
    elif variant and variant.startswith("K"):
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
        group,k=key.split(".")
        if variant in ("KPF3", "KPF4") and (group not in c or k not in c[group]):
            raise ValueError(f"unknown {variant} override {key}")
        c[group][k]=val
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
    if m.get("decoder_style","legacy") not in ("legacy","layerwise","multi_condition") or m.get("temporal_kind","attention") not in ("attention","ssm"):raise ValueError("invalid decoder/temporal kind")
    if m.get("scan_order")=="axial" and m.get("decoder_style") not in ("layerwise","multi_condition"):raise ValueError("axial requires a spatial decoder")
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
    if m.get("response_style","legacy") not in ("legacy","local") or (m.get("response_style")=="local" and (m["object"] not in ("response","residual") or m["localization"]!="offset" or m.get("prediction")!="x0" or m.get("framework")!="ddim")):
        raise ValueError("local response requires dense x0 DDIM offset representation")
    if m.get("decoder_ffn","standard") not in ("standard","local_gated") or (m.get("decoder_ffn")=="local_gated" and (m.get("decoder_style") not in ("layerwise","multi_condition") or m["object"] not in ("response","residual"))):
        raise ValueError("local gated FFN requires dense spatial decoder")
    if m.get("decoder_condition_cache") and (m.get("decoder_style") not in ("layerwise","multi_condition") or m["object"] not in ("response","residual")):
        raise ValueError("decoder condition cache requires dense spatial decoder")
    if m.get("template_cache") and m["encoder"]!="enhanced":
        raise ValueError("template cache requires enhanced encoder")
    if not 0<=m.get("diffusion_grid_prob",0)<=1 or (m.get("diffusion_grid_prob",0)>0 and not 1<=m.get("diffusion_train_nfe",4)<=m["diff_steps"]):
        raise ValueError("invalid mixed diffusion timestep schedule")
    taps=m.get("prior_taps",[])
    if taps and (not m.get("rgb_prior") or len(taps)!=m.get("cross_depth") or sorted(set(taps))!=taps or min(taps)<0 or max(taps)>=m["prior_depth"]):
        raise ValueError("prior taps must be sorted unique valid layer IDs, one per cross layer")
    if m.get("backbone_kind")=="hierarchical_joint":
        required={"encoder":"enhanced","cross_depth":4,"dim":128,"heads":4,
                  "patch":16,"spectral_groups":4,"visual_tokens":4,"temporal_kind":"ssm",
                  "decoder_style":"multi_condition","condition_mode":"layer_modulated",
                  "decoder_ffn":"local_gated","layers":4,"mixer":"mamba",
                  "object":"response","mode":"diffusion","framework":"ddim",
                  "prediction":"x0","response_style":"local","localization":"offset"}
        if any(m.get(k)!=v for k,v in required.items()):raise ValueError("incompatible KPF3 architecture")
        if m.get("stem_dims")!=[32,64,128] or m.get("stem_depths")!=[2,2] or m.get("decoder_memory_pool")!=[2,2]:
            raise ValueError("invalid KPF3 stem or memory shape")
        if not all(m.get(k) for k in ("group_fusion","group_prompts","temporal_group",
                                      "temporal_current_read","sensor_adapter","spatial_mixer")):
            raise ValueError("KPF3 requires joint group/temporal conditioning")
        if any(m.get(k) for k in ("rgb_prior","enhanced_spectral_ssm","use_history","experts","self_condition","decoder_local")):
            raise ValueError("unexpected KPF3 branch")
        if d.get("search_crop_mode")!="gt_jitter" or c["train"].get("sampling")!="uniform":
            raise ValueError("KPF3 requires full-coverage GT-jitter training")
    if m.get("backbone_kind")=="kpf4_dssab":
        if m.get("vit_source", "mae") not in ("mae", "dassp_vipt"):
            raise ValueError("unsupported KPF4 ViT source")
        required={"encoder":"enhanced","cross_depth":4,"dim":128,"heads":4,
                  "patch":16,"spectral_groups":4,"visual_tokens":4,"temporal_kind":"ssm",
                  "decoder_style":"multi_condition","condition_mode":"layer_modulated",
                  "decoder_ffn":"local_gated","layers":4,"mixer":"mamba",
                  "object":"residual","mode":"diffusion","framework":"ddim",
                  "prediction":"x0","response_style":"local","localization":"offset"}
        if any(m.get(k)!=v for k,v in required.items()):
            raise ValueError("incompatible KPF4 architecture")
        if m.get("stem_dims")!=[32,64,128] or m.get("stem_depths")!=[2,2] or m.get("decoder_memory_pool")!=[2,2]:
            raise ValueError("invalid KPF4 stem or memory shape")
        if any(m.get(k) for k in ("rgb_prior","enhanced_spectral_ssm","use_history","experts","self_condition","decoder_local")):
            raise ValueError("unexpected KPF4 branch")
        if d.get("search_crop_mode")!="gt_jitter" or c["train"].get("sampling")!="uniform" or d.get("band_dropout")!=0:
            raise ValueError("KPF4 requires full-coverage native-band GT-jitter training")
        if d.get("sampling_protocol") not in ("kpf4_causal_all_anchors", "kpf4_causal_fixed3") or d.get("clip_len")!=3 or d.get("clip_span")!=12:
            raise ValueError("KPF4 causal sampling recipe mismatch")
        if c["train"].get("vit_lr")!=1e-5 or c["train"].get("lr")!=1e-4:
            raise ValueError("KPF4 learning rates must match preregistered recipe")
    return c
