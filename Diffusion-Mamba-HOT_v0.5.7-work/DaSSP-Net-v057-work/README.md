# Quick Start

## The soure code of the paper "Multi-domain Universal Representation Learning for Hyperspectral Object Tracking".

## 1. Environment Setting
The environment configuration follows [https://github.com/jiawen-zhu/ViPT](https://github.com/jiawen-zhu/ViPT/tree/main).

For this checkout, use the existing `SSTtrack_newenv` Conda environment:
```
conda activate SSTtrack_newenv
cd /data/zhouyiqing/tmp/HyperDasspSMP/DaSSP-Net
```
The project interpreter is `/data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python`.

## 2. Hyperspectral Video Dataset
+ The HOT2023, HOT2020, and HOT2022 datasets are from "https://www.hsitracking.com/".
+ The IMEC25 dataset is from paper "Histograms of oriented mosaic gradients for snapshot spectral image description".

## 3. Path Setting
+ The local `data` link points to `/data/zhouyiqing/tmp/OSTrack/OSTrack-main/data`; the generated train and test local settings use that directory. To recreate the link: `ln -s /data/zhouyiqing/tmp/OSTrack/OSTrack-main/data data`.
+ To regenerate the local settings: `python tracking/create_default_local_file.py --workspace_dir . --data_dir ./data --save_dir ./output`
+ HOT2023 training data is in `data/HOT2023/training`; validation data is in `data/HOT2023/validation`. The loader accepts frames directly inside each sequence folder, as in the existing OSTrack data layout.

## 4. First-satge train in HOT2023
(a) Download pretrained model and put in the folder "pretrained_model", which is available in  
    - https://pan.baidu.com/s/1qRuCKQ2hhE5-MhrkeLiEQA
    - Access code: 2025    

(b) The training path is set in `lib/train/admin/local.py` as `hsi_dir`.

(c) Run: `python tracking/train.py --script vipt --config deep_all --mode single --save_dir ./output`

## 5. Second-satge train in HOT2023
(a) Use the model trained in first stage and put in the folder "pretrained_model", which is available in  
    - https://pan.baidu.com/s/1WJLo72hwzr6y_BtjFFp-Dg
    - Access code: 2025    

(b) The training path remains `data/HOT2023/training`.

(c) Fix all parameter, only train the domain adapter in each hyperspectral domain.

(d) Run: `python tracking/train.py --script vipt --config deep_all --mode single --save_dir ./output`

## 6. Test
(a) Download testing model in  
    - https://pan.baidu.com/s/1WJLo72hwzr6y_BtjFFp-Dg
    - Access code: 2025
    
(b) Put the testing model in the folder "final_model".

(c) Run in HOT2023 from the repository root, replacing the model filename with the downloaded checkpoint:
```
python tracking/test_hsi_mgpus_all.py --dataset_name HOT23VAL --data_path data/HOT2023/validation/HSI-VIS --model_path final_model/your_checkpoint.pth.tar
python tracking/test_hsi_mgpus_all.py --dataset_name HOT23VAL --data_path data/HOT2023/validation/HSI-NIR --model_path final_model/your_checkpoint.pth.tar
python tracking/test_hsi_mgpus_all.py --dataset_name HOT23VAL --data_path data/HOT2023/validation/HSI-RedNIR --model_path final_model/your_checkpoint.pth.tar
```

(d) HOT2020 and HOT2022 are not present in the linked data directory. The IMEC25 data is present under `data/IMEC25Dataset`, but it has a different layout from the HOT2023 evaluation script.

## 7. GMMT dual-condition experiment

See [docs/GMMT_implementation_training.md](docs/GMMT_implementation_training.md). The experiment first trains a DaSSP baseline from `pretrained_model/ViPT_all.tar`, then trains the frozen-baseline GMMT model and an RGB-only control, and finally evaluates HOT2023 VIS/NIR/RedNIR validation AUC. Run the pipeline on a chosen GPU with:

```bash
CUDA_VISIBLE_DEVICES=2 bash scripts/train_gmmt_pipeline.sh
CUDA_VISIBLE_DEVICES=1 bash scripts/evaluate_gmmt.sh
```

The second command waits for final checkpoints before evaluation. Training logs, checkpoints, and AUC summaries are written under `output/`.

For the independent effective Batch 16 experiment, run `CUDA_VISIBLE_DEVICES=0 bash scripts/train_gmmt_bs16.sh`. It uses the same trained DaSSP baseline and writes checkpoints and validation results under `output_bs16/`.

The completed GMMT experiments currently underperform the DaSSP baseline on HOT2023. See [docs/GMMT_failure_diagnosis.md](docs/GMMT_failure_diagnosis.md) before using these checkpoints or retraining.

## 8. Cite
```
@article{LI2025111389,
title = {Multi-domain universal representation learning for hyperspectral object tracking},
author = {Zhuanfeng Li and Fengchao Xiong and Jianfeng Lu and Jing Wang and Diqi Chen and Jun Zhou and Yuntao Qian},
journal = {Pattern Recognition},
volume = {162},
pages = {111389},
year = {2025},
issn = {0031-3203},
doi = {https://doi.org/10.1016/j.patcog.2025.111389},
}
```


## 9. Contact
* lizhuanfeng@njust.edu.cn;
* If you have any questions, just contact me.
