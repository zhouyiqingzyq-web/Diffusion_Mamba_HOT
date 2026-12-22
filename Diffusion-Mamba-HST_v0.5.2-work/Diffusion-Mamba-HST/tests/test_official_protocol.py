import json,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from lib.config import load
from lib.data.protocol import verify_protocol
from lib.data.manifest import audit
from lib.train.data.dataset import PairDataset,ClipDataset
from scripts.make_toy import make
from scripts.watch_epochs import monitor

class OfficialProtocolTest(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name);self.manifest=make(self.root/"data",official=True)
    def test_full_coverage(self):
        c=load("configs/smoke.yaml","KP3")
        r=verify_protocol(self.manifest,c["data"])
        self.assertEqual(2,r["train"]["sequences"]);self.assertEqual(2,r["validation"]["sequences"])
        self.assertEqual(6,r["train"]["eligible_examples"])
    def test_missing_training_sequence(self):
        raw=json.loads(self.manifest.read_text());raw["sequences"].pop(0);self.manifest.write_text(json.dumps(raw))
        with self.assertRaisesRegex(ValueError,"coverage mismatch"):verify_protocol(self.manifest)
    def test_no_third_split(self):
        raw=json.loads(self.manifest.read_text());raw["sequences"][0]["split"]="dev";self.manifest.write_text(json.dumps(raw))
        with self.assertRaisesRegex(ValueError,"exactly"):verify_protocol(self.manifest)
    def test_training_leading_absence_uses_first_valid_template(self):
        import numpy as np
        c=load("configs/smoke.yaml","KP3")["data"]
        c["clip_len"]=3;c["clip_span"]=5
        gt=self.root/"data/training/train_0/gt.txt"
        boxes=np.loadtxt(gt,delimiter=","); boxes[:2]=-1
        np.savetxt(gt,boxes,delimiter=",",fmt="%d")
        pairs=PairDataset(self.manifest,"train",c)
        self.assertTrue(all(j>2 for i,j in pairs.pairs if i==0))
        clips=ClipDataset(self.manifest,"train",c)
        for index,(i,_) in enumerate(clips.pairs):
            if i==0:
                _,zidx,selected=clips.indices(index)
                self.assertGreaterEqual(zidx,2)
                self.assertLess(zidx,selected[0])
                sample=clips[index]
                self.assertEqual(3,sample["x"].shape[0])
                break
        else:self.fail("leading-absence sequence has no eligible clip")
    def test_explicit_falsecolor_derived_roots_are_reported(self):
        import shutil
        root=self.root/"data"
        source=root/"training/train_0"
        derived=root/"training/HSI-VIS-FalseColor/train_0"
        derived.mkdir(parents=True)
        shutil.copyfile(source/"gt.txt",derived/"gt.txt")
        raw=json.loads(self.manifest.read_text())
        with self.assertRaisesRegex(ValueError,"coverage mismatch"):
            verify_protocol(self.manifest)
        raw["derived_roots"]={"train":["training/HSI-VIS-FalseColor"]}
        self.manifest.write_text(json.dumps(raw))
        with self.assertRaisesRegex(ValueError,"missing native counterpart"):
            verify_protocol(self.manifest)
        (root/"training/HSI-VIS").mkdir()
        report=verify_protocol(self.manifest)
        self.assertEqual(1,report["train"]["derived_gt_count"])
        self.assertEqual(1,len(report["train"]["derived_unpaired"]))
    def test_confirmed_distinct_group_does_not_exempt_content_duplicate(self):
        import shutil
        raw=json.loads(self.manifest.read_text())
        raw["sequences"][0]["group_id"]="VIS/shared"
        raw["sequences"][2]["group_id"]="VIS/shared"
        self.manifest.write_text(json.dumps(raw))
        self.assertEqual(1,len(audit(self.manifest)["cross_split_collisions"]))
        raw["confirmed_distinct_groups"]=["VIS/shared"]
        self.manifest.write_text(json.dumps(raw))
        self.assertEqual([],audit(self.manifest)["cross_split_collisions"])
        source=self.root/"data/training/train_0/000.npy"
        target=self.root/"data/validation/validation_0/000.npy"
        shutil.copyfile(source,target)
        self.assertTrue(audit(self.manifest,hash_mode=True)["cross_split_collisions"])
    def test_exact_shared_frame_exception_requires_different_target_and_no_extra_duplicate(self):
        import shutil,numpy as np
        root=self.root/"data"
        source=root/"training/train_0/000.npy"
        target=root/"validation/validation_0/000.npy"
        shutil.copyfile(source,target)
        gt=root/"validation/validation_0/gt.txt"
        boxes=np.loadtxt(gt,delimiter=",");boxes[:2,0]+=1
        np.savetxt(gt,boxes,delimiter=",",fmt="%.6f")
        raw=json.loads(self.manifest.read_text())
        raw["confirmed_shared_frames"]=[{"train_id":"training/train_0",
            "validation_id":"validation/validation_0","train_first":"000.npy",
            "validation_first":"000.npy","count":1}]
        self.manifest.write_text(json.dumps(raw))
        self.assertEqual(1,audit(self.manifest,hash_mode=True)["confirmed_shared_frame_pairs"])
        self.assertEqual([],audit(self.manifest,hash_mode=True)["cross_split_collisions"])
        shutil.copyfile(root/"training/train_0/001.npy",root/"validation/validation_0/001.npy")
        self.assertEqual(1,len(audit(self.manifest,hash_mode=True)["cross_split_collisions"]))
        raw["confirmed_shared_frames"][0]["count"]=2
        self.manifest.write_text(json.dumps(raw))
        self.assertEqual([],audit(self.manifest,hash_mode=True)["cross_split_collisions"])
        shutil.copyfile(root/"training/train_0/002.npy",root/"validation/validation_0/000.npy")
        with self.assertRaisesRegex(ValueError,"pixels differ"):
            audit(self.manifest,hash_mode=True)
    def test_wait_ignores_partial_and_fails_on_gap(self):
        ck=self.root/"ck";ck.mkdir();(ck/"epoch_001.pt.tmp").write_text("incomplete")
        status=self.root/"status.json";status.write_text(json.dumps({"state":"succeeded"}))
        a=SimpleNamespace(manifest=str(self.manifest),checkpoints=str(ck),out=str(self.root/"eval"),
                          train_status=str(status),epochs=2,poll_seconds=.01,nfe=2,wait_timeout=.1)
        with self.assertRaisesRegex(RuntimeError,"ended before"):monitor(a)
        self.assertFalse((self.root/"eval"/"epoch_001").exists())
