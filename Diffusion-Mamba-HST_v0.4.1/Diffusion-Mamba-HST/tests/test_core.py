"""Fast CPU reference checks. Synthetic fixtures only, not a scientific benchmark."""
import copy,tempfile,unittest,json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from dmhst.config import load,ROOT
from dmhst.data import PairDataset,crop_spec,to_crop,from_crop,audit,load_manifest,decode
from dmhst.diffusion import Diffusion
from dmhst.model import Tracker,BoxCodec,ReferenceSelectiveSSM,Mixer
from dmhst.metrics import scores
from dmhst.evaluate import track_sequence
from scripts.make_toy import make

class Core(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2); torch.manual_seed(11);np.random.seed(11)
        cls.tmp=tempfile.TemporaryDirectory();cls.manifest=make(cls.tmp.name)
        cls.cfg=load(ROOT/"configs/smoke.yaml","A0")
        cls.batch=next(iter(DataLoader(PairDataset(cls.manifest,"train",cls.cfg["data"]),batch_size=2)))
    @classmethod
    def tearDownClass(cls): cls.tmp.cleanup()
    def test_geometry_roundtrip(self):
        b=np.array([15,20,6,7],np.float32);spec=crop_spec(b,4)
        np.testing.assert_allclose(from_crop(to_crop(b,spec),spec),b,atol=1e-5)
    def test_audit(self):
        r=audit(self.manifest,True);self.assertEqual(r["frames"],36);self.assertEqual(r["cross_split_collisions"],[])
    def test_band_padding(self):
        s=load_manifest(self.manifest,"train")[0];cube,mask,w=decode(s,0,8)
        self.assertEqual(mask.sum(),5);self.assertEqual(cube[~mask].abs().sum(),0)
    def test_raw_mosaic_order(self):
        from PIL import Image
        path=Path(self.tmp.name)/"mosaic.png"
        a=np.zeros((6,8),dtype=np.uint8)
        a[0::2,0::2]=10;a[0::2,1::2]=20;a[1::2,0::2]=30;a[1::2,1::2]=40
        Image.fromarray(a).save(path)
        s={"paths":[path],"layout":"mosaic","mosaic_shape":[2,2],"band_order":[[1,1],[0,0],[0,1]],"value_scale":100}
        cube,m,_=decode(s,0,4)
        torch.testing.assert_close(cube[:3,0,0],torch.tensor([.4,.1,.2]))
        self.assertEqual(tuple(cube.shape),(4,3,4))
        self.assertEqual(int(m.sum()),3)
    def test_cross_split_group_collision(self):
        raw=json.loads(Path(self.manifest).read_text())
        raw["sequences"][0]["group_id"]="same_recording"
        raw["sequences"][2]["group_id"]="same_recording"
        path=Path(self.tmp.name)/"collision.json";path.write_text(json.dumps(raw))
        self.assertTrue(audit(path)["cross_split_collisions"])
    def test_diffusion(self):
        d=Diffusion(20);x=torch.rand(2,3,4)*2-1;noise=torch.randn_like(x);k=torch.tensor([0,19])
        a=d.coeff(k,x);torch.testing.assert_close(d.noise(x,k,noise),a.sqrt()*x+(1-a).sqrt()*noise)
        for n in (1,2,4,8):
            calls=[];out=d.sample(x.shape,x.device,lambda inp,t:(calls.append(t[0].item()) or x),n)
            self.assertEqual(len(calls),n);torch.testing.assert_close(x,out)
    def test_metric(self):
        s=scores([[0,0,10,10]],[[0,0,10,10]]);self.assertAlmostEqual(s["AUC"],20/21);self.assertEqual(s["DP20"],1)
    def test_masked_scan(self):
        c=load(ROOT/"configs/smoke.yaml","A1")["model"];m=Mixer(c)
        x=torch.randn(1,5,c["dim"]);mask=torch.tensor([[0,1,0,1,1]],dtype=torch.bool)
        y=m(x,mask)
        torch.testing.assert_close(y[:,mask[0]],m.run(x[:,mask[0]]))
        self.assertEqual(y[:,~mask[0]].abs().sum().item(),0.)
    def test_all_variants(self):
        variants=["A0","A1","A2","A3","B1d","B1","B3d","B3","B4d","B4","B5d","B5","B6","C_add","C_concat","C_film","C_cross","C_token","S_raster","S_zigzag","S_forward","E_x0","E_eps","E_v","E_flow"]+[f"D{i}" for i in range(8)]
        b=self.batch
        for v in variants:
            with self.subTest(variant=v):
                c=load(ROOT/"configs/smoke.yaml",v)["model"]
                codec=BoxCodec(c["candidates"],c["latent_dim"]) if c["object"]=="latent" else None
                m=Tracker(c,codec);opt=torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],lr=1e-3)
                loss=m.loss(b);self.assertTrue(torch.isfinite(loss));loss.backward()
                grads=[p.grad for p in m.parameters() if p.grad is not None]
                self.assertTrue(grads);self.assertTrue(all(torch.isfinite(g).all() for g in grads))
                if codec: self.assertTrue(all(p.grad is None for p in codec.parameters()))
                opt.step();m.eval();pred,n=m.predict({k:x for k,x in b.items() if k not in ("target","visible")},nfe=2)
                self.assertEqual(tuple(pred.shape),(2,4));self.assertTrue(torch.isfinite(pred).all())
                self.assertEqual(n,2 if c["mode"]=="diffusion" else 1)
    def test_masked_band_invariance(self):
        b={k:x.clone() for k,x in self.batch.items()};alt={k:x.clone() for k,x in b.items()}
        alt["x"][~alt["xm"]]=999; alt["z"][~alt["zm"]]=-999
        for v in ["A0","D7"]:
            m=Tracker(load(ROOT/"configs/smoke.yaml",v)["model"]).eval()
            with torch.no_grad():
                a=m.context(b)["feat"];b2=m.context(alt)["feat"]
            torch.testing.assert_close(a,b2)
    def test_no_future_annotation(self):
        s=load_manifest(self.manifest,"dev")[0];c=load(ROOT/"configs/smoke.yaml","A3")
        model=Tracker(c["model"]).eval()
        p,*_=track_sequence(model,s,c["data"],torch.device("cpu"),2,41,0)
        altered=copy.deepcopy(s);altered["boxes"][1:]=10000
        q,*_=track_sequence(model,altered,c["data"],torch.device("cpu"),2,41,0)
        np.testing.assert_array_equal(p,q)
    def test_all_invalid_negative(self):
        b={k:x.clone() for k,x in self.batch.items()};b["visible"].fill_(False)
        for v in ("A0","A3","B1","B4","B5"):
            m=Tracker(load(ROOT/"configs/smoke.yaml",v)["model"])
            loss=m.loss(b);self.assertTrue(torch.isfinite(loss));loss.backward()
if __name__=="__main__":unittest.main()
