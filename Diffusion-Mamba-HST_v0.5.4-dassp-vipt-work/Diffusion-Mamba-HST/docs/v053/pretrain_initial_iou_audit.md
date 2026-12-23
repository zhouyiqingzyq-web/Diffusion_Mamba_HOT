# Pretrained weight and early IoU audit

The loaded prior is the local `mae_pretrain_vit_base.pth` with SHA256
`aec5f0b68e5f3193a00b07bc65a37440db549c15b36b8bea242606cc40c4bc5d`.
Actual assembly in `output/v053_pipeline/diagnostics/optimizer_audit.json`
mapped 150/150 tensors; the model has 89,602,522 parameters, of which
32,156,890 are trainable. The early eight ViT blocks are frozen; the last
four and newly initialized components are trainable. This identifies the
weight mapping, not the external pretraining dataset or contamination risk.

The v0.5.2 epoch 2 old-source replay produced two identical 87-sequence OPE
prediction sets (28,330 scored frames; AUC 0.2913512, DP20 0.4464273).
Training-only GT-crop probe results for seven early frames per domain are in
`output/v053_pipeline/diagnostics/gt_crop_probe_epoch_002.csv`: online versus
previous-GT-centered crop mean IoU was VIS 0.7834/0.7832, NIR 0.6052/0.6167,
RedNIR 0.5274/0.6437. This tiny selected diagnostic cannot determine a
whole-domain or whole-training cause.

The v0.5.3 epoch 1 trainer reported mean base argmax IoU 0.31133 and mean
final argmax IoU 0.40195 on its real, GT-centred training clips. Its final
training IoU uses random diffusion time/noise and is not NFE4 closed-loop OPE.
Both came from the same epoch's 99,654 real supervised search frames.
The first logged microbatch had loss 18.4859 and no completed update; by
microbatch 500, the running epoch loss was 9.3949 after 250 updates, with
zero AMP skips in the recorded window. These are training observations, not
evidence that the pretraining source or any individual component caused
the initial IoU.
The epoch 1 independent validation OPE is running; its eventual score must
not be inferred from these training IoUs.

The four-stage feature RMS/gradient/update trace, fixed-t versus random-t
final IoU on fixed clips, GT-free NFE4 first-failure trace, and training-only
short-fit test have not yet been completed. They remain `UNKNOWN`, so no
initialization or prior change is supported. In particular, a randomly
initialized localization head and a pre-trained MAE image representation
have different roles; low early IoU alone cannot identify a weight-load
defect.
