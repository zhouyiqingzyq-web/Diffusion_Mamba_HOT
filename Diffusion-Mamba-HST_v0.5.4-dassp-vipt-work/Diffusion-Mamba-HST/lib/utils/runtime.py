import hashlib, json, random, time, platform, os
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path
import numpy as np
import torch

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def worker_init(worker):
    np.random.seed(torch.initial_seed()%2**32); random.seed(torch.initial_seed())

def select_device(name):
    if name=="auto": name="cuda" if torch.cuda.is_available() else "cpu"
    d=torch.device(name)
    if d.type=="cuda" and not torch.cuda.is_available(): raise RuntimeError("CUDA not available")
    return d

_CPU_AUDIT_KEYS = {"sample_id", "template_index", "source_index", "crop_spec", "spatial_padding"}
def to_device(b,device):
    return {k:(v if k in _CPU_AUDIT_KEYS else v.to(device,non_blocking=v.is_pinned()))
            if isinstance(v,torch.Tensor) else v for k,v in b.items()}

def sync(device):
    if device.type=="cuda": torch.cuda.synchronize(device)

def json_write(path,value):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+".tmp"); tmp.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)); tmp.replace(path)

def manifest_digest(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def source_digest(root):
    """Hash local executable source without requiring Git metadata."""
    root=Path(root)
    digest=hashlib.sha256()
    for dirname in ("lib","scripts","tracking"):
        for path in sorted((root/dirname).rglob("*.py")):
            digest.update(str(path.relative_to(root)).encode())
            digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()

def package_version(name):
    try: return version(name)
    except PackageNotFoundError: return None

def env_info(device):
    return {"torch":torch.__version__,"python":platform.python_version(),"device":str(device),"gpu":torch.cuda.get_device_name(device) if device.type=="cuda" else None,"cuda":torch.version.cuda,"threads":torch.get_num_threads(),"mamba_ssm":package_version("mamba-ssm"),"causal_conv1d":package_version("causal-conv1d")}

def atomic_save(obj,path):
    path=Path(path); tmp=path.with_suffix(path.suffix+".tmp"); torch.save(obj,tmp); tmp.replace(path)
