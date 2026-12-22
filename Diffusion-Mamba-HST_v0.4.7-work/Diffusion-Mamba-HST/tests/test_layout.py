"""Architecture boundaries and compatibility regression checks."""
import tempfile,unittest,subprocess,sys,json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from lib.config import load,ROOT
from lib.models import make_model,Tracker
from lib.train.actors import DMHSTActor
from lib.train.data import ClipDataset
from lib.data import load_manifest
from lib.test.tracker import OnlineTracker,track_sequence
from dmhst.model import Tracker as CompatibleTracker
from dmhst.train import make_model as compatible_factory
from scripts.make_toy import make

class Layout(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2);torch.manual_seed(91);np.random.seed(91)
        cls.tmp=tempfile.TemporaryDirectory();cls.manifest=make(cls.tmp.name)
        cls.cfg=load(ROOT/"configs/smoke.yaml","KT3")
        cls.batch=next(iter(DataLoader(ClipDataset(cls.manifest,"train",cls.cfg["data"]),batch_size=2)))
    @classmethod
    def tearDownClass(cls):cls.tmp.cleanup()
    def test_compatibility_aliases(self):
        self.assertIs(Tracker,CompatibleTracker)
        self.assertIs(make_model,compatible_factory)
        self.assertTrue(Tracker.__module__.startswith("lib.models."))
        self.assertTrue(DMHSTActor.__module__.startswith("lib.train.actors."))
        self.assertTrue(ClipDataset.__module__.startswith("lib.train.data."))
    def test_actor_owns_training(self):
        model=make_model(self.cfg);actor=DMHSTActor(model)
        from unittest.mock import patch
        torch.manual_seed(13)
        with patch.object(model,"loss",side_effect=AssertionError("engine must not call model.loss")):
            loss,status=actor(self.batch)
        self.assertTrue(torch.isfinite(loss));self.assertFalse(status["loss"].requires_grad)
        self.assertEqual(len(status["frames"]),self.batch["x"].shape[1])
        loss.backward();grads={k:v.grad.clone() for k,v in model.named_parameters() if v.grad is not None}
        model.zero_grad();torch.manual_seed(13)
        compat=model.loss(self.batch);compat.backward()
        torch.testing.assert_close(loss,compat,rtol=0,atol=0)
        for k,v in model.named_parameters():
            if k in grads:torch.testing.assert_close(v.grad,grads[k],rtol=0,atol=0)
    def test_direct_script_training_entry(self):
        out=Path(self.tmp.name)/"direct_entry"
        cmd=[sys.executable,str(ROOT/"tracking/train.py"),"--manifest",str(self.manifest),
             "--config",str(ROOT/"configs/smoke.yaml"),"--variant","KT3","--device","cpu","--backend","reference",
             "--max-batches","1","--out",str(out)]
        proc=subprocess.run(cmd,cwd=ROOT,check=True,capture_output=True,text=True)
        self.assertTrue((out/"last.pt").is_file())
        rec=json.loads((out/"train.jsonl").read_text().splitlines()[0])
        self.assertEqual(rec["optimizer_updates"],1)
        self.assertEqual(rec["debug_max_batches"],1)
    def test_online_lifecycle(self):
        model=make_model(self.cfg).eval()
        seq=load_manifest(self.manifest,"dev")[0]
        tracker=OnlineTracker(model,self.cfg["data"],torch.device("cpu"),2,17)
        first=tracker.initialize(seq,seq["boxes"][0],warmup=1)
        self.assertNotIn("boxes",tracker.sequence);self.assertNotIn("valid",tracker.sequence)
        self.assertIsNone(tracker.state)
        with self.assertRaises(ValueError):tracker.track(2)
        pred,*_=tracker.track(1);self.assertIsNotNone(tracker.state)
        tracker.initialize(seq,seq["boxes"][0],warmup=1)
        self.assertIsNone(tracker.state)
        pred2,*_=tracker.track(1);np.testing.assert_array_equal(pred,pred2)
        seq_pred,*_=track_sequence(model,seq,self.cfg["data"],torch.device("cpu"),2,17,1)
        np.testing.assert_array_equal(seq_pred[0],first);np.testing.assert_array_equal(seq_pred[1],pred)

if __name__=="__main__":unittest.main()
