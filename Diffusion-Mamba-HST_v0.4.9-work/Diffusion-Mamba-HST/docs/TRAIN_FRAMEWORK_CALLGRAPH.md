# v0.4.4 call graph and tensor contract

```text
tracking.train
  → lib.train.run_training.run (same CLI)
  → lib.train.train_script.run (resolved config, manifest/protocol, model, actor, optimizer)
  → lib.train.base_functions.build_train_dataset / build_train_loader / build_optimizer
  → lib.train.data.causal (eligible anchors, chronological selection)
  → lib.train.data.dataset (frame assembly)
  → lib.train.data.processing.HSITrackingProcessing (train crop and labels)
  → lib.data.hsi_reader.decode + lib.data.processing (physical HSI and shared geometry)
  → lib.train.data.augmentation.augment_clip
  → lib.train.trainers.TrackerTrainer.train_one_epoch
  → lib.train.actors.DMHSTActor → lib.models.dmhst
  → lib.train.trainers.BaseTrainer.save_checkpoint

scripts.train_and_watch → scripts.watch_epochs → tracking.test
  → lib.test.evaluation.runner → lib.test.tracker.dmhst.OnlineTracker
```

The training dataset returns tensors `z,x,zm,xm,zw,xw,hist,hm,target,visible`. Collation gives `x,z: B,T,C,H,W`, band masks `B,T,C`, wavelength/index metadata `B,T,C,2`, history `B,T,H,4`, history mask `B,T,H`, target `B,T,4` and visibility `B,T`. In the real KP3 run, B=4, T=3, C=32, template 128², search 256²; the three physical domains decode 15/16/25 channels before padding and augmentation. `zm/xm/hm/visible` are bool; image and geometry tensors are float32. Unknown physical wavelengths have known flag zero. No sequence ID or GT-derived crop offset is passed to the model. `target` and `visible` remain actor supervision fields; the model's conditioner contains no reads of them.

The model context is built once per search step. Its group visual state is fed to the next search step in the same clip; each new clip starts with state `None`. Diffusion DDIM iterations reuse that frame's context and do not advance video state. The online tracker initializes from the first GT, then uses prior predicted boxes to crop and update state once for each consecutive frame. Future GT and visibility perturbation produced identical predictions for a full 68-frame real validation sequence (`runs/v044_audit/preflight_online_native.json`).

The official protocol has one training loader over every eligible anchor and no training-side validation loader. The separate watcher reads complete `epoch_NNN.pt` files in order and invokes `tracking.test --split validation`. It does not feed evaluation metrics into the trainer.
