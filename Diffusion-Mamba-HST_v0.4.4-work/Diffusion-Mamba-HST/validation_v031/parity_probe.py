import argparse,hashlib,json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from dmhst.config import load,ROOT,read
from dmhst.model import Tracker,BoxCodec
from dmhst.data import PairDataset,ClipDataset
p=argparse.ArgumentParser(description="Compare fixed-seed synthetic probes across source revisions")
p.add_argument("--manifest",required=True);p.add_argument("--out",required=True)
args=p.parse_args()
if not json.loads(Path(args.manifest).read_text()).get("synthetic"):raise ValueError("synthetic manifests only")
torch.set_num_threads(2)
def digest(items):
    h=hashlib.sha256()
    for key,t in items:
        h.update(str(key).encode());h.update(str(tuple(t.shape)).encode());h.update(str(t.dtype).encode());h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()
experiments=read(ROOT/"configs/experiments.yaml");abl=read(ROOT/"configs/ablations.yaml")
h=read(ROOT/"configs/enhanced.yaml")["variants"]
k=read(ROOT/"configs/next.yaml")["variants"]
variants=list(experiments)+list(abl)+list(h)+["H"+x for x in experiments if x.startswith("B")]+list(k)
results={}
for v in variants:
    c=load(ROOT/"configs/smoke.yaml",v)
    if c["model"].get("rgb_prior"):continue
    torch.manual_seed(192);np.random.seed(192)
    ds=(ClipDataset if c["data"]["clip_len"]>1 else PairDataset)(args.manifest,"train",c["data"])
    b=next(iter(DataLoader(ds,batch_size=2)))
    torch.manual_seed(987)
    mc=c["model"];codec=BoxCodec(mc["candidates"],mc["latent_dim"]) if mc["object"]=="latent" else None
    m=Tracker(mc,codec)
    w=digest(m.state_dict().items())
    torch.manual_seed(86);loss=m.loss(b);loss.backward()
    grads=digest((n,p.grad) for n,p in m.named_parameters() if p.grad is not None)
    m.eval();frame={x:y[:,0] if b["x"].ndim==5 else y for x,y in b.items() if x not in ("target","visible")}
    pred,calls,state=m.predict(frame,2,torch.Generator().manual_seed(44),return_state=True)
    if state is not None:
        frame.update(visual_state=state,visual_valid=torch.ones(len(pred),dtype=torch.bool))
        pred2,calls2,state2=m.predict(frame,2,torch.Generator().manual_seed(45),return_state=True)
        state_hash=digest(enumerate(state2 if isinstance(state2,tuple) else (state2,)))
    else:pred2=pred;calls2=calls;state_hash=None
    results[v]={"config":c,"input":digest(b.items()),"weights":w,"loss":float(loss.detach()),"gradients":grads,"prediction":digest([("first",pred),("second",pred2)]),"state":state_hash,"calls":[calls,calls2]}
Path(args.out).write_text(json.dumps(results,indent=2))
print("variants",len(results))
