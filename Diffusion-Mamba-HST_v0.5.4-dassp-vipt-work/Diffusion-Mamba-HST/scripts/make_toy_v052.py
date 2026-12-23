"""Create an explicitly synthetic three-domain paired fixture for lifecycle checks."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",required=True)
    args=parser.parse_args()
    root=Path(args.out).resolve()
    root.mkdir(parents=True,exist_ok=True)
    sequences=[]
    for split,physical in (("train","training"),("validation","validation")):
        for domain,side,bands in (("RedNIR",4,15),("VIS",4,16),("NIR",5,25)):
            name="synthetic_"+domain.lower()
            raw=root/physical/f"HSI-{domain}"/name
            fc=root/physical/f"HSI-{domain}-FalseColor"/name
            raw.mkdir(parents=True,exist_ok=True);fc.mkdir(parents=True,exist_ok=True)
            boxes=[]
            for index in range(10 if split=="train" else 4):
                h=w=32
                yy,xx=np.meshgrid(np.arange(h),np.arange(w),indexing="ij")
                cube=np.stack([((xx*(b+2)+yy*(b+3)+index*17+(0 if split=="train" else 41))%900+40).astype(np.uint16)
                               for b in range(bands)])
                mosaic=np.zeros((h*side,w*side),np.uint16)
                for b in range(bands):mosaic[b//side::side,b%side::side]=cube[b]
                Image.fromarray(mosaic).save(raw/f"{index+1:04}.png")
                rgb=np.stack((cube[0],cube[min(5,bands-1)],cube[min(10,bands-1)]),-1)
                rgb=np.clip(rgb/4,0,255).astype(np.uint8)
                cv2.imwrite(str(fc/f"{index+1:04}.jpg"),rgb[:,:,::-1])
                boxes.append(f"{8+index},{8+index},8,8")
            (raw/"groundtruth_rect.txt").write_text("\n".join(boxes)+"\n")
            sequences.append({"split":split,"domain":domain,"layout":"mosaic",
                              "mosaic_shape":[side,side],
                              "band_order":[[b//side,b%side] for b in range(bands)],
                              "value_scale":1023.0,
                              "id":f"{physical}/HSI-{domain}/{name}",
                              "frames_glob":str((raw.relative_to(root)/"*.png")),
                              "gt":str((raw.relative_to(root)/"groundtruth_rect.txt")),
                              "fc_root":str(fc.relative_to(root)),"paired_fc_required":True})
    manifest={"root":".","synthetic":True,"protocol":"training_validation",
              "paired_fc_protocol":"synthetic_current_frame_rgb_v052",
              "split_roots":{"train":["training"],"validation":["validation"]},
              "sequences":sequences}
    path=root/"manifest.json";path.write_text(json.dumps(manifest,indent=2)+"\n")
    print(path)


if __name__=="__main__":main()
