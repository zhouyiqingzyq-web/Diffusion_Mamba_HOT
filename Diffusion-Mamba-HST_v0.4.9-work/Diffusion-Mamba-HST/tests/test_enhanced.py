"""Enhanced CPU checks with wholly synthetic inputs and local mock prior weights."""
import copy,tempfile,unittest
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from dmhst.config import load,ROOT
from dmhst.data import ClipDataset,load_manifest
from dmhst.model import Tracker,BoxCodec
from dmhst.evaluate import track_sequence
from dmhst.spatial_prior import SpatialPrior
from scripts.make_toy import make

class Enhanced(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2);torch.manual_seed(17);np.random.seed(17)
        cls.tmp=tempfile.TemporaryDirectory()
        cls.manifest=make(cls.tmp.name)
        cls.cfg=load(ROOT/"configs/smoke.yaml","H3")
        cls.ds=ClipDataset(cls.manifest,"train",cls.cfg["data"])
        cls.batch=next(iter(DataLoader(cls.ds,batch_size=2)))
    @classmethod
    def tearDownClass(cls):cls.tmp.cleanup()
    def test_clip_indices_shared_template(self):
        for i in range(len(self.ds)):
            si,z,ids=self.ds.indices(i)
            self.assertLess(z,ids[0]);self.assertEqual(ids,sorted(set(ids)));self.assertEqual(len(ids),3)
            item=self.ds[i]
            torch.testing.assert_close(item["z"][0],item["z"][2])
            torch.testing.assert_close(item["zm"][0],item["xm"][2])
    def test_variants(self):
        variants=["H0","H1","H2","H3","H3_no_group","H3_no_sensor","H3_no_time","H3_no_multiscale","H3_shallow","H3_moe","H3_field","H3_legacy",
                  "HB1d","HB1","HB3d","HB3","HB4d","HB4","HB5d","HB5","HB6"]
        for v in variants:
            with self.subTest(variant=v):
                c=load(ROOT/"configs/smoke.yaml",v)["model"]
                codec=BoxCodec(c["candidates"],c["latent_dim"]) if c["object"]=="latent" else None
                m=Tracker(c,codec)
                loss=m.loss(self.batch);self.assertTrue(torch.isfinite(loss));loss.backward()
                self.assertTrue(all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None))
                torch.optim.AdamW([p for p in m.parameters() if p.requires_grad]).step()
                b={k:v[:,0] for k,v in self.batch.items()}
                m.eval();pred,n,state=m.predict(b,2,return_state=True)
                self.assertTrue(torch.isfinite(pred).all());self.assertEqual(n,2 if c["mode"]=="diffusion" else 1)
                self.assertEqual(state is not None,c["encoder"]=="enhanced" and c["visual_tokens"]>0)
    def test_mixed_sensor_mask_and_experts(self):
        c=load(ROOT/"configs/smoke.yaml","H3_moe")["model"];m=Tracker(c)
        mask=torch.arange(32)[None]<torch.tensor([15,16,25])[:,None]
        wave=torch.stack([torch.linspace(.4,1,32),torch.ones(32)],-1).repeat(3,1,1)
        wave[1,:,1]=0
        x=torch.randn(3,32,32,32);z=torch.randn(3,32,16,16)
        b=dict(x=x,z=z,xm=mask,zm=mask,xw=wave,zw=wave,hist=torch.zeros(3,3,4),hm=torch.zeros(3,3,dtype=torch.bool))
        alt={k:v.clone() for k,v in b.items()}
        alt["x"][~mask]=float("nan");alt["z"][~mask]=999;alt["xw"][~mask]=float("nan");alt["zw"][~mask]=999
        a=m.context(b);q=m.context(alt)
        torch.testing.assert_close(a["feat"],q["feat"])
        self.assertEqual(sum(a["stats"]["expert_dispatch"]),3*c["spectral_groups"]*c["expert_topk"])
        self.assertTrue(torch.isfinite(a["aux"]))
        self.assertEqual(tuple(a["feat"].shape),(3,16,16))
        a["feat"].square().mean().backward()
        grad=m.conditioner.groups.exp.router.weight.grad
        self.assertIsNotNone(grad);self.assertTrue(torch.isfinite(grad).all())
    def test_temporal_state_bptt_and_nfe(self):
        m=Tracker(self.cfg["model"]);b={k:v[:,0] for k,v in self.batch.items()}
        s=m.context(b)["next_state"];s.retain_grad()
        second={k:v[:,1] for k,v in self.batch.items()}
        second.update(visual_state=s,visual_valid=torch.ones(len(s),dtype=torch.bool))
        m.loss(second).backward()
        self.assertIsNotNone(s.grad);self.assertGreater(float(s.grad.abs().sum()),0)
        m.eval();_,_,s1=m.predict(second,1,return_state=True);_,_,s4=m.predict(second,4,return_state=True)
        torch.testing.assert_close(s1,s4)
        _,_,reset=m.predict(b,1,return_state=True)
        torch.testing.assert_close(reset,s.detach())
    def test_no_future_annotation(self):
        s=load_manifest(self.manifest,"dev")[0];m=Tracker(self.cfg["model"]).eval()
        p,*_=track_sequence(m,s,self.cfg["data"],torch.device("cpu"),2,41,1)
        altered=copy.deepcopy(s);altered["boxes"][1:]=10000
        q,*_=track_sequence(m,altered,self.cfg["data"],torch.device("cpu"),2,41,1)
        np.testing.assert_array_equal(p,q)
    def test_negative_loss_and_offset_roundtrip(self):
        m=Tracker(self.cfg["model"]);b={k:v[:,0].clone() for k,v in self.batch.items()}
        b["visible"].fill_(True)
        ctx=m.context(b);state,heat,index=m.response_target(b,ctx)
        p=m.decode_response(state,ctx)[torch.arange(len(state)),index]
        torch.testing.assert_close(p,b["target"])
        b["visible"].fill_(False);loss=m.loss(b);self.assertTrue(torch.isfinite(loss));loss.backward()
    def test_prior_strict_local_load(self):
        c=load(ROOT/"configs/smoke.yaml","H3_prior",{"model.prior_dim":16,"model.prior_heads":2,"model.prior_depth":1,"model.prior_patch":8,"model.prior_grid":2})["model"]
        m=Tracker(c);prior=m.conditioner.prior;b={k:v[:,0] for k,v in self.batch.items()}
        with self.assertRaises(RuntimeError):m.context(b)
        mapping={"patch.weight":"patch_embed.proj.weight","patch.bias":"patch_embed.proj.bias","cls":"cls_token","pos":"pos_embed",
                 "norm.weight":"norm.weight","norm.bias":"norm.bias"}
        for k,v in {"norm1.weight":"norm1.weight","norm1.bias":"norm1.bias","norm2.weight":"norm2.weight","norm2.bias":"norm2.bias","attn.in_proj_weight":"attn.qkv.weight","attn.in_proj_bias":"attn.qkv.bias","attn.out_proj.weight":"attn.proj.weight","attn.out_proj.bias":"attn.proj.bias","mlp.0.weight":"mlp.fc1.weight","mlp.0.bias":"mlp.fc1.bias","mlp.2.weight":"mlp.fc2.weight","mlp.2.bias":"mlp.fc2.bias"}.items():mapping["blocks.0."+k]="blocks.0."+v
        own=prior.state_dict();src={v:own[k].clone() for k,v in mapping.items()}
        path=Path(self.tmp.name)/"mock_prior.pt";torch.save({"model":{}},path)
        with self.assertRaises(ValueError):prior.load_local(path)
        torch.save({"model":src},path);prior.load_local(path)
        self.assertTrue(bool(prior.loaded));loss=m.loss(b);loss.backward()
        self.assertTrue(all(p.grad is None for k,p in prior.named_parameters() if not k.startswith("projector.")))
        self.assertIsNotNone(prior.projector[1].weight.grad)
        # Checkpoint contains the full frozen prior; no external path required for restore.
        other=Tracker(c);other.load_state_dict(m.state_dict());self.assertTrue(bool(other.conditioner.prior.loaded))
        torch.testing.assert_close(other.context(b)["feat"],m.context(b)["feat"])

if __name__=="__main__":unittest.main()
