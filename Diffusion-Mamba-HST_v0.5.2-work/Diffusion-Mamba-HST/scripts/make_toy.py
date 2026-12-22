"""Generate synthetic moving-target cubes solely for execution checks, never HOT results."""
import argparse,json
from pathlib import Path
import numpy as np
def make(root,official=False):
    root=Path(root).resolve();root.mkdir(parents=True,exist_ok=True);rng=np.random.default_rng(231)
    seqs=[]
    for split in (("train","validation") if official else ("train","dev","test")):
        for j in range(2):
            sid=f"{split}_{j}"; sid=(("training" if split=="train" else "validation")+"/"+sid) if official else sid; sd=root/sid;sd.mkdir(parents=True,exist_ok=True);g=[]
            bands=5+j*2; wave=np.linspace(450,850,bands).tolist()
            for i in range(6):
                x=10+i*2+j;y=14+i+j;w=10;h=8
                cube=rng.normal(.15,.025,(48,64,bands)).astype(np.float32)
                cube[y:y+h,x:x+w]+=np.linspace(.15,.65,bands,dtype=np.float32)
                np.save(sd/f"{i:03}.npy",cube);g.append([x,y,w,h])
            np.savetxt(sd/"gt.txt",g,delimiter=",",fmt="%d")
            seqs.append(dict(id=sid,split=split,domain=f"toy_{bands}",frames_glob=f"{sid}/*.npy",gt=f"{sid}/gt.txt",layout="HWC",value_scale=1,wavelengths_nm=wave))
    payload={"root":".","synthetic":True,"sequences":seqs}
    if official:payload.update(protocol="training_validation",split_roots={"train":["training"],"validation":["validation"]})
    path=root/"manifest.json";path.write_text(json.dumps(payload,indent=2));return path
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",required=True);p.add_argument("--official",action="store_true");a=p.parse_args();print(make(a.out,a.official))
