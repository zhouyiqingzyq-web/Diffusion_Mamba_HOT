"""CPU structural checks of v0.3; synthetic inputs only."""
import copy,tempfile,unittest
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from dmhst.config import load,ROOT,read
from dmhst.data import ClipDataset,load_manifest,domain_sampling_weights
from dmhst.model import Tracker,BoxCodec,box_to_points,points_to_box
from dmhst.temporal import SelectiveStep,Cache
from dmhst.decoder import spatial_order
from dmhst.evaluate import track_sequence
from scripts.make_toy import make

class V03(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2);torch.manual_seed(31);np.random.seed(31)
        cls.tmp=tempfile.TemporaryDirectory();cls.manifest=make(cls.tmp.name)
        cls.cfg=load(ROOT/"configs/smoke.yaml","KT3");cls.ds=ClipDataset(cls.manifest,"train",cls.cfg["data"])
        cls.batch=next(iter(DataLoader(cls.ds,batch_size=2)))
        cls.frame={k:v[:,0] for k,v in cls.batch.items()}
    @classmethod
    def tearDownClass(cls):cls.tmp.cleanup()
    def test_variants(self):
        for v in read(ROOT/"configs/next.yaml")["variants"]:
            if v in ("K3_prior","K3_deepprior"):continue
            with self.subTest(variant=v):
                c=load(ROOT/"configs/smoke.yaml",v)["model"];c["layers"]=2
                codec=BoxCodec(c["candidates"],c["latent_dim"]) if c["object"]=="latent" else None
                m=Tracker(c,codec);loss=m.loss(self.batch)
                self.assertTrue(torch.isfinite(loss));loss.backward()
                self.assertTrue(all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None))
                pred,calls,state=m.predict(self.frame,2,return_state=True)
                self.assertEqual(pred.shape,(2,4));self.assertTrue(torch.isfinite(pred).all())
                self.assertEqual(calls,2 if c["mode"] in ("diffusion","refine") else 1)
    def test_step_cache_and_selectivity(self):
        cell=SelectiveStep(8,8,4,3)
        x=torch.randn(2,3,8,requires_grad=True);y1,c,h=cell(x);y2,c2,h2=cell(x,c,h)
        self.assertFalse(torch.allclose(h,h2));y2.sum().backward();self.assertIsNotNone(x.grad)
        fresh,_,fresh_h=cell(x)
        reset,_,reset_h=cell(x,c,h,torch.tensor([False,True]))
        torch.testing.assert_close(reset[0],fresh[0]);torch.testing.assert_close(reset_h[0],fresh_h[0])
        torch.testing.assert_close(reset[1],y2[1])
    def test_streaming_cache_bptt_and_nfe(self):
        m=Tracker(self.cfg["model"]);ctx=m.context(self.frame);state=ctx["next_state"]
        self.assertIsInstance(state,Cache);state.ssm.retain_grad();state.conv.retain_grad()
        frame={k:v[:,1] for k,v in self.batch.items()}
        frame.update(visual_state=state,visual_valid=torch.ones(2,dtype=torch.bool))
        loss=m.loss(frame);loss.backward()
        # current-frame loss reads previous readout; hidden state reaches later readout
        third={k:v[:,2] for k,v in self.batch.items()}
        m.zero_grad();s0=m.context(self.frame)["next_state"];s0.ssm.retain_grad();s0.conv.retain_grad()
        frame["visual_state"]=s0;s1=m.context(frame)["next_state"]
        third.update(visual_state=s1,visual_valid=torch.ones(2,dtype=torch.bool))
        m.loss(third).backward()
        self.assertGreater(float(s0.ssm.grad.abs().sum()),0)
        self.assertGreater(float(s0.conv.grad.abs().sum()),0)
        m.eval();frame["visual_state"]=state
        _,_,s1=m.predict(frame,1,return_state=True);_,_,s4=m.predict(frame,4,return_state=True)
        for a,b in zip(s1,s4):torch.testing.assert_close(a,b)
    def test_online_no_future_annotation_and_reset(self):
        m=Tracker(self.cfg["model"]).eval();s=load_manifest(self.manifest,"dev")[0]
        p,*_=track_sequence(m,s,self.cfg["data"],torch.device("cpu"),2,21,1)
        altered=copy.deepcopy(s);altered["boxes"][1:]=9999
        q,*_=track_sequence(m,altered,self.cfg["data"],torch.device("cpu"),2,21,1)
        np.testing.assert_array_equal(p,q)
    def test_scan_rectangular(self):
        for axis in ("row","column","raster"):
            ids=spatial_order(3,5,axis,torch.device("cpu"))
            torch.testing.assert_close(ids[ids.argsort()],torch.arange(15))
            if axis!="raster":
                y,x=ids//5,ids%5
                self.assertTrue(((y[1:]-y[:-1]).abs()+(x[1:]-x[:-1]).abs()==1).all())
    def test_points_roundtrip(self):
        b=torch.tensor([[.05,.85,.9,.8],[.6,.4,.3,.2]])
        p=box_to_points(b);self.assertTrue((p.abs()<=1).all())
        torch.testing.assert_close(points_to_box(p),b)
    def test_refinement_determinism_and_budget(self):
        m=Tracker(load(ROOT/"configs/smoke.yaml","K1_refine")["model"]).eval()
        p,n=m.predict(self.frame,4,torch.Generator().manual_seed(1))
        q,_=m.predict(self.frame,4,torch.Generator().manual_seed(2))
        torch.testing.assert_close(p,q);self.assertEqual(n,4)
        with self.assertRaises(ValueError):m.predict(self.frame,5)
    def test_self_condition_passes(self):
        from unittest.mock import patch
        c=load(ROOT/"configs/smoke.yaml","K3_sc")["model"];c["self_condition_prob"]=1.
        m=Tracker(c);seen=[]
        fn=m.denoise
        def wrapped(s,t,ctx,self_cond=None):
            seen.append(self_cond);return fn(s,t,ctx,self_cond)
        with patch.object(m,"denoise",wrapped):
            loss=m.loss(self.frame);loss.backward()
            self.assertEqual(len(seen),2);self.assertIsNone(seen[0]);self.assertFalse(seen[1].requires_grad)
            seen.clear();m.predict(self.frame,4)
            self.assertEqual(len(seen),4);self.assertIsNone(seen[0]);self.assertTrue(all(v is not None for v in seen[1:]))
    def test_deep_prior_mock_load(self):
        c=load(ROOT/"configs/smoke.yaml","K3_deepprior",{"model.prior_dim":16,"model.prior_heads":2,"model.prior_depth":2,"model.prior_patch":8,"model.prior_grid":2,"model.prior_taps":[0,1]})["model"]
        m=Tracker(c);prior=m.conditioner.prior
        mapping={"patch.weight":"patch_embed.proj.weight","patch.bias":"patch_embed.proj.bias","cls":"cls_token","pos":"pos_embed","norm.weight":"norm.weight","norm.bias":"norm.bias"}
        for i in range(2):
            for k,v in {"norm1.weight":"norm1.weight","norm1.bias":"norm1.bias","norm2.weight":"norm2.weight","norm2.bias":"norm2.bias","attn.in_proj_weight":"attn.qkv.weight","attn.in_proj_bias":"attn.qkv.bias","attn.out_proj.weight":"attn.proj.weight","attn.out_proj.bias":"attn.proj.bias","mlp.0.weight":"mlp.fc1.weight","mlp.0.bias":"mlp.fc1.bias","mlp.2.weight":"mlp.fc2.weight","mlp.2.bias":"mlp.fc2.bias"}.items():mapping[f"blocks.{i}.{k}"]=f"blocks.{i}.{v}"
        own=prior.state_dict();path=Path(self.tmp.name)/"mock_deep.pt"
        torch.save({v:own[k].clone() for k,v in mapping.items()},path);prior.load_local(path)
        loss=m.loss(self.batch);loss.backward()
        self.assertTrue(all(p.grad is None for n,p in prior.named_parameters() if not n.startswith("projector.")))
        for proj in prior.projector:self.assertGreater(float(proj[1].weight.grad.abs().sum()),0)
        test=Tracker(c);test.load_state_dict(m.state_dict());torch.testing.assert_close(test.context(self.frame)["feat"],m.context(self.frame)["feat"])
    def test_domain_balanced_sampler(self):
        class Uneven:
            seqs=[{"domain":"VIS"},{"domain":"NIR"}]
            pairs=[(0,i) for i in range(10)]+[(1,0),(1,1)]
        w,counts=domain_sampling_weights(Uneven())
        self.assertEqual(counts,{"VIS":10,"NIR":2})
        torch.testing.assert_close(w[:10].sum(),w[10:].sum())
    def test_spectral_invalid_nan(self):
        m=Tracker(load(ROOT/"configs/smoke.yaml","K3_spec")["model"]).eval()
        b={k:v.clone() for k,v in self.frame.items()}
        alt={k:v.clone() for k,v in b.items()}
        for k in ("z","x"):
            alt[k][~alt[k+"m"]]=float("nan");alt[k+"w"][~alt[k+"m"]]=float("nan")
        torch.testing.assert_close(m.context(b)["feat"],m.context(alt)["feat"])
if __name__=="__main__":unittest.main()
