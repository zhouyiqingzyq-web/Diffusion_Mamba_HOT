"""Structural tests for KT3+; CPU reference backend, synthetic data only."""
import copy
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import torch
from pathlib import Path
from torch.utils.data import DataLoader
from lib.config import ROOT, load, read, validate
from lib.models import make_model
from lib.models.dmhst.layers.temporal import Cache
from lib.train.actors import DMHSTActor
from lib.train.data import ClipDataset
from lib.data import load_manifest
from lib.test.tracker import OnlineTracker, track_sequence
from scripts.make_toy import make


class KT3PlusTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2);torch.manual_seed(42);np.random.seed(42)
        cls.tmp=tempfile.TemporaryDirectory()
        cls.manifest=make(cls.tmp.name)
        cls.cfg=load(ROOT/"configs/smoke.yaml","KP3")
        data=ClipDataset(cls.manifest,"train",cls.cfg["data"])
        cls.batch=next(iter(DataLoader(data,batch_size=2)))
        cls.frame={k:v[:,0].clone() for k,v in cls.batch.items()}

    @classmethod
    def tearDownClass(cls):cls.tmp.cleanup()

    def model(self,v="KP3"):
        return make_model(load(ROOT/"configs/smoke.yaml",v))

    def test_all_plus_variants_forward_backward_and_predict(self):
        for variant in read(ROOT/"configs/kt3_plus.yaml")["variants"]:
            with self.subTest(variant=variant):
                m=self.model(variant)
                loss,status=DMHSTActor(m)(self.batch)
                self.assertTrue(torch.isfinite(loss))
                self.assertEqual(len(status["frames"]),self.batch["x"].shape[1])
                loss.backward()
                self.assertTrue(all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None))
                m.eval();p,n,state=m.predict(self.frame,2,return_state=True)
                self.assertTrue(torch.isfinite(p).all())
                self.assertEqual(n,2 if m.mode=="diffusion" else 1)
                self.assertIsInstance(state,Cache)

    def test_original_variant_unchanged(self):
        m=self.model("KT3")
        for key in ("group_prompts","temporal_group","temporal_current_read","decoder_condition_cache","template_cache"):
            self.assertFalse(m.c[key])
        self.assertEqual(m.c["response_style"],"legacy")
        self.assertEqual(m.c["diffusion_grid_prob"],0)
        self.assertIsNone(m.conditioner.group_prompts)
        self.assertFalse(hasattr(m.conditioner.temporal,"read_current"))

    def test_factorial_controls(self):
        c=[load(ROOT/"configs/smoke.yaml",v) for v in ("KP0","KP1","KP2","KP3")]
        for x in c[1:]:
            self.assertEqual(x["data"],c[0]["data"])
            self.assertEqual(x["train"],c[0]["train"])
            self.assertEqual({k:v for k,v in x["model"].items() if k not in ("mode","mixer")},
                             {k:v for k,v in c[0]["model"].items() if k not in ("mode","mixer")})
        self.assertEqual([(x["model"]["mode"],x["model"]["mixer"]) for x in c],
                         [("direct","transformer"),("direct","mamba"),("diffusion","transformer"),("diffusion","mamba")])

    def test_local_target_and_decoding_round_trip(self):
        m=self.model();b=dict(self.frame)
        b["target"]=torch.tensor([[.36,.42,.25,.31],[.9,.8,.1,.2]])
        b["visible"]=torch.tensor([True,False]);ctx=m.context(b);actor=DMHSTActor(m)
        state,hm,idx=actor.response_target(b,ctx);local=actor.local_support(b,ctx)
        self.assertGreater(int(local[0].sum()),0);self.assertFalse(local[1].any().item())
        self.assertTrue((state[...,1:][~local]==0).all().item())
        self.assertTrue((state[1,:,0]==-1).all().item())
        decoded=m.decode_response(state,ctx)
        torch.testing.assert_close(decoded[0,local[0]],b["target"][0].expand(int(local[0].sum()),4))
        loss=actor.loss_frame(b,ctx);loss.backward();self.assertTrue(torch.isfinite(loss))

    def test_current_recurrence_has_one_frame_gradient(self):
        m=self.model()
        b=dict(self.frame);b["visible"]=torch.ones(2,dtype=torch.bool)
        DMHSTActor(m)(b)[0].backward()
        # Current selection recurrence receives localization supervision even
        # before there is a previous cache or a second frame.
        for module in (m.conditioner.temporal.cell.x_proj,m.conditioner.temporal.read_current,
                       m.conditioner.group_prompts[0].cross):
            grad=sum(float(p.grad.abs().sum()) for p in module.parameters() if p.grad is not None)
            self.assertGreater(grad,0)
        m.zero_grad()
        state=m.context(b)["next_state"]
        state.ssm.retain_grad();state.conv.retain_grad()
        nextb={k:v[:,1] for k,v in self.batch.items()}
        nextb.update(visual_state=state,visual_valid=torch.ones(2,dtype=torch.bool))
        DMHSTActor(m)(nextb)[0].backward()
        self.assertGreater(float(state.ssm.grad.abs().sum()),0)
        self.assertGreater(float(state.conv.grad.abs().sum()),0)

    def test_invalid_bands_nfe_invariant_and_reset(self):
        m=self.model().eval();b={k:v.clone() for k,v in self.frame.items()}
        alt={k:v.clone() for k,v in b.items()}
        for k in ("z","x"):
            alt[k][~alt[k+"m"]]=float("nan");alt[k+"w"][~alt[k+"m"]]=float("nan")
        ctx=m.context(b);ctx2=m.context(alt)
        torch.testing.assert_close(ctx["feat"],ctx2["feat"])
        for a,c in zip(ctx["next_state"],ctx2["next_state"]):torch.testing.assert_close(a,c)
        b.update(visual_state=ctx["next_state"],visual_valid=torch.ones(2,dtype=torch.bool))
        _,_,s1=m.predict(b,1,return_state=True)
        _,_,s4=m.predict(b,4,return_state=True)
        for a,c in zip(s1,s4):torch.testing.assert_close(a,c)
        b["visual_valid"].zero_()
        reset=m.context(b)
        torch.testing.assert_close(reset["feat"],ctx["feat"])
        for a,c in zip(reset["next_state"],ctx["next_state"]):torch.testing.assert_close(a,c)

    def test_cache_parity_and_call_counts(self):
        m=self.model().eval();uncached=self.model("KP3_no_cache").eval()
        uncached.load_state_dict(m.state_dict(),strict=True)
        b=dict(self.frame)
        cache=m.encode_template(b["z"],b["zm"],b["zw"])
        b_cached=dict(b,template_cache=cache)
        with patch.object(m.conditioner.stem,"forward",wraps=m.conditioner.stem.forward) as stem, \
             patch.object(m.blocks[0].cond,"forward",wraps=m.blocks[0].cond.forward) as cond:
            p,n,s=m.predict(b_cached,4,torch.Generator().manual_seed(8),return_state=True)
            self.assertEqual(stem.call_count,1);self.assertEqual(cond.call_count,1)
        q,_,s2=uncached.predict(b,4,torch.Generator().manual_seed(8),return_state=True)
        torch.testing.assert_close(p,q)
        for a,c in zip(s,s2):torch.testing.assert_close(a,c)
        seq=load_manifest(self.manifest,"dev")[0]
        pred,*_=track_sequence(m,seq,self.cfg["data"],torch.device("cpu"),2,71,0)
        pred2,*_=track_sequence(uncached,seq,self.cfg["data"],torch.device("cpu"),2,71,0)
        np.testing.assert_allclose(pred,pred2,rtol=1e-5,atol=1e-5)
        fake=copy.deepcopy(seq);fake["boxes"][1:]=999
        pred3,*_=track_sequence(m,fake,self.cfg["data"],torch.device("cpu"),2,71,0)
        np.testing.assert_array_equal(pred,pred3)
        online=OnlineTracker(m,self.cfg["data"],torch.device("cpu"),2,71)
        online.initialize(seq,seq["boxes"][0]);online.track(1)
        online.initialize(seq,seq["boxes"][0]);self.assertIsNone(online.state)
        np.testing.assert_allclose(online.track(1)[0],pred[1])

    def test_schedule_and_absence(self):
        m=self.model();m.c["diffusion_grid_prob"]=1.
        actor=DMHSTActor(m);k=actor.diffusion_steps(128,torch.device("cpu"))
        self.assertTrue(set(k.tolist()).issubset(set(m.diff.times(4))))
        self.assertIn(m.diff.steps-1,k.tolist())
        b=dict(self.frame,visible=torch.zeros(2,dtype=torch.bool))
        loss,status=actor(b);loss.backward();self.assertTrue(torch.isfinite(loss))
        self.assertEqual(float(status["frames"][0]["diff_geometry"]),0.)

    def test_config_rejects_inconsistent_slots(self):
        c=copy.deepcopy(self.cfg);c["model"]["visual_tokens"]=2
        with self.assertRaises(ValueError):validate(c)


if __name__=="__main__":unittest.main()
