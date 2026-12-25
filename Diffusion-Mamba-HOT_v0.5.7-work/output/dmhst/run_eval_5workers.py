#!/usr/bin/env python3
import os, subprocess, time, json
from pathlib import Path
from multiprocessing import Process

ROOT = Path('/data/zhouyiqing/tmp/Diffusion_Mamba_HOT')
PROJ = ROOT / 'DaSSP-Net-v057-work'
PY = '/data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python'
CKPT_DIR = ROOT / 'output/dmhst/KPF4_HOT2023_seed0_v057_t3_b8_gpu1_focalfix/checkpoints/train/vipt/dm_hot_deep_all'
OUT = ROOT / 'output/dmhst/KPF4_HOT2023_seed0_v057_t3_b8_gpu1_focalfix/eval_hot2023_all_epochs_gpu2_5workers'
DOMAINS = [('vis','HSI-VIS'), ('nir','HSI-NIR'), ('rednir','HSI-RedNIR')]
GPUS = [0, 2, 3]

def free_mib(gpu):
    try:
        s = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.free', '--format=csv,noheader,nounits'], text=True)
        for line in s.splitlines():
            i, m = [x.strip() for x in line.split(',')]
            if int(i) == gpu: return int(m)
    except Exception:
        pass
    return 0

def worker(wid, epochs):
    log = OUT / f'worker{wid}.log'; OUT.mkdir(parents=True, exist_ok=True)
    def note(x):
        with log.open('a') as f: f.write(time.strftime('%F %T') + ' ' + x + '\n')
    for ep in epochs:
        gpu = None
        while gpu is None:
            choices = [(free_mib(g), g) for g in GPUS if free_mib(g) >= 18000]
            if choices: gpu = max(choices)[1]
            else:
                note(f'epoch {ep}: waiting for free GPU'); time.sleep(30)
        note(f'epoch {ep}: GPU {gpu} start')
        base = OUT / f'ep{ep:04d}'
        ckpt = CKPT_DIR / f'all_ViPTrack_ep{ep:04d}.pth.tar'
        for mode, domain in DOMAINS:
            data = ROOT / '../OSTrack/OSTrack-main/data/HOT2023/validation' / domain
            od = base / mode; od.mkdir(parents=True, exist_ok=True)
            cmd = [PY, '-u', str(PROJ/'tracking/test_hsi_mgpus_all.py'), '--dataset_name','HOT23VAL', '--yaml_name','dm_hot_deep_all', '--epoch',str(ep), '--num_gpus','1', '--mode','sequential', '--model_path',str(ckpt), '--data_path',str(data), '--result_dir',str(od/'results'), '--metrics_file',str(od/'metrics.json')]
            env = os.environ.copy(); env['CUDA_VISIBLE_DEVICES'] = str(gpu)
            with (od/'stdout.log').open('w') as f:
                rc = subprocess.run(cmd, cwd=PROJ, env=env, stdout=f, stderr=subprocess.STDOUT).returncode
            if rc: note(f'epoch {ep} {mode}: FAILED rc={rc}'); break
        else: note(f'epoch {ep}: DONE')

if __name__ == '__main__':
    eps = list(range(1, 21))
    ps = []
    for wid in range(5):
        p = Process(target=worker, args=(wid, eps[wid::5]), daemon=False); p.start(); ps.append(p)
    print('workers:', [p.pid for p in ps], flush=True)
    for p in ps: p.join()
