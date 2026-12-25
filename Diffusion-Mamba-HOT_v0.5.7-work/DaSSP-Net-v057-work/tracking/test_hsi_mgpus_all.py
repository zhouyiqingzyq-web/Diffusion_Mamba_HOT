import os
import cv2
import sys
from os.path import join, isdir, abspath, dirname
import numpy as np
import argparse
import json
import math
prj = join(dirname(__file__), '..')
if prj not in sys.path:
    sys.path.append(prj)

from lib.test.tracker.vipt import ViPTTrack
import lib.test.parameter.vipt_hsi as rgbt_params
import multiprocessing
import torch
import time
from glob import glob

def X2Cube(img, B=[4, 4], skip = [4, 4], bandNumber=16):
    # Parameters
    M, N = img.shape
    col_extent = N - B[1] + 1
    row_extent = M - B[0] + 1
    # Get Starting block indices
    start_idx = np.arange(B[0])[:, None] * N + np.arange(B[1])
    # Generate Depth indeces
    didx = M * N * np.arange(1)
    start_idx = (didx[:, None] + start_idx.ravel()).reshape((-1, B[0], B[1]))
    # Get offsetted indices across the height and width of input array
    offset_idx = np.arange(row_extent)[:, None] * N + np.arange(col_extent)
    # Get all actual indices & index into input array for final output
    out = np.take(img, start_idx.ravel()[:, None] + offset_idx[::skip[0], ::skip[1]].ravel())
    out = np.transpose(out)
    DataCube = out.reshape(M//B[0], N//B[1], bandNumber)

    hsi_min = np.min(DataCube, axis=(0,1), keepdims=True)
    hsi_max = np.max(DataCube, axis=(0,1), keepdims=True)
    hsi_normed = (DataCube - hsi_min) / ((hsi_max - hsi_min) + 1e-6) * 255
    hsi_normed = hsi_normed.astype(np.uint8)
    return hsi_normed

def getGTBbox(gt_filename):
    f = open(gt_filename, 'r')
    arr = f.readlines()
    gt = []
    for dd in arr:
        dd = dd.strip()
        kk = dd.split()
        gt.append(list(map(int, kk)))
    return gt

def genConfig(seq_path, set_type=None, train_data_type=''):
    if set_type == 'IMEC16':
        rgb_dir = join(seq_path, 'HSI-FalseColor')
        hsi_dir = join(seq_path, 'HSI')
        rgb_images = sorted(glob(join(rgb_dir, '*.jpg')))
        hsi_images = sorted(glob(join(hsi_dir, '*.png')))
        gt = getGTBbox(join(rgb_dir, 'groundtruth_rect.txt'))
        if not rgb_images or len(rgb_images) != len(hsi_images) or len(rgb_images) != len(gt):
            raise ValueError(f'Incomplete IMEC16 sequence: {seq_path}')
        if [os.path.splitext(os.path.basename(p))[0] for p in rgb_images] != [
                os.path.splitext(os.path.basename(p))[0] for p in hsi_images]:
            raise ValueError(f'Misaligned IMEC16 frames: {seq_path}')
        return rgb_images, gt, hsi_images
    if set_type == 'IMEC25':
        # IMEC25 stores a 5x5 HSI mosaic and annotations in mosaic pixels.
        # Match the existing OSTrack IMEC25 protocol: integer-divide the
        # x,y,w,h annotations by five before tracking at decoded resolution.
        hsi_images = sorted(glob(join(seq_path, 'imgs', '*.tif')))
        rgb_dir = join(seq_path, 'HSI-FalseColor')
        rgb_images = [join(rgb_dir, os.path.splitext(os.path.basename(p))[0] + '.jpg')
                      for p in hsi_images]
        gt_file = join(seq_path, 'groundtruth_rect.txt')
        gt = np.loadtxt(gt_file, delimiter=',', dtype=np.float64).reshape(-1, 4)
        if not hsi_images or len(hsi_images) != len(gt) or any(
                not os.path.isfile(path) for path in rgb_images):
            raise ValueError(f'Incomplete IMEC25 sequence: {seq_path}')
        return rgb_images, np.floor(gt / 5).astype(int).tolist(), hsi_images
    hsi_img_dir = join(seq_path, 'img') if isdir(join(seq_path, 'img')) else seq_path
    HSI_img_list = sorted(glob(join(hsi_img_dir, '*.png')))
    if train_data_type == 'vis':
        rgb_seq_path = seq_path.replace('HSI-VIS','HSI-VIS-FalseColor')
    elif train_data_type == 'nir':
        rgb_seq_path = seq_path.replace('HSI-NIR','HSI-NIR-FalseColor')
    elif train_data_type == 'rednir':
        rgb_seq_path = seq_path.replace('HSI-RedNIR','HSI-RedNIR-FalseColor')
    else:
        raise Exception
    rgb_img_dir = join(rgb_seq_path, 'img') if isdir(join(rgb_seq_path, 'img')) else rgb_seq_path
    RGB_img_list = sorted(glob(join(rgb_img_dir, '*.jpg')))
    RGB_gt = getGTBbox(join(seq_path, 'groundtruth_rect.txt'))
    assert len(HSI_img_list) == len(RGB_img_list)
    assert len(RGB_img_list) == len(RGB_gt)
    return RGB_img_list, RGB_gt, HSI_img_list



def run_sequence(seq_name, seq_home, dataset_name, yaml_name, num_gpu=2, debug=0,
                 epoch=60, model_path='', mode_type='', max_frames=0,
                 head_policy='generated', sample_ensemble=1,
                 temporal_ablation='configured', history_guard=False,
                 multi_template_history='configured', multi_template_query='recurrent',
                 record_frame_diagnostics=False, box_clip_margin=0):
    train_data_type=mode_type 
    if mode_type == 'vis':
        cellSize = 4
    elif mode_type == 'nir':
        cellSize = 5
    elif mode_type == 'rednir':
        cellSize = 4
    else:
        raise Exception

    try:
        worker_name = multiprocessing.current_process().name
        worker_id = int(worker_name[worker_name.find('-') + 1:]) - 1
        gpu_id = worker_id % num_gpu
        torch.cuda.set_device(gpu_id)
    except:
        pass

    params = rgbt_params.parameters(yaml_name, epoch)
    params.checkpoint = model_path
    params.temporal_ablation = temporal_ablation
    params.history_guard = history_guard
    params.multi_template_history = multi_template_history
    params.multi_template_query = multi_template_query
    params.record_frame_diagnostics = record_frame_diagnostics
    params.box_clip_margin = box_clip_margin
    vipt = ViPTTrack(params) 
    tracker = OSTrack_HOT(tracker=vipt, record_head_diagnostics=record_frame_diagnostics)
    seq_path = seq_home + '/' + seq_name
    print ('seq_path = ', seq_path)
    
    print('——————————Process sequence: '+ seq_name +'——————————————')
    RGB_img_list, RGB_gt, HSI_img_list = genConfig(seq_path, dataset_name, train_data_type)

    selected_images = RGB_img_list[:max_frames] if max_frames else RGB_img_list
    result = np.zeros((len(selected_images), 4), dtype=np.float64)
    result[0] = np.copy(RGB_gt[0])
    frame_diagnostics = []
    for frame_idx, rgb_img in enumerate(selected_images):
        image = cv2.cvtColor(cv2.imread(rgb_img), cv2.COLOR_BGR2RGB)
        hsi_img = cv2.imread(HSI_img_list[frame_idx], -1)
        hsi_img_norm = X2Cube(hsi_img, B=[cellSize,cellSize], skip=[cellSize,cellSize], bandNumber=cellSize*cellSize)
        if train_data_type == 'rednir':
            hsi_img_norm = hsi_img_norm[:,:,:-1]

        frame = np.concatenate((image, hsi_img_norm), axis=2)
        if frame_idx == 0:
            # initialization
            print ('cnt = ', frame_idx+1, ' , bbox = ', np.array(RGB_gt[0]), ' gt_arr[cnt] = ', RGB_gt[0])
            tracker.initialize(frame, RGB_gt[0], semantic_template_path=rgb_img)
        elif frame_idx > 0:
            # track
            previous_box = list(vipt.state) if record_frame_diagnostics else None
            region = tracker.track(frame, train_data_type, head_policy=head_policy,
                                   sample_ensemble=sample_ensemble,
                                   frame_path=rgb_img)
            print ('cnt = ', frame_idx+1, ' , bbox = ', np.array(region), ' gt_arr[cnt] = ', RGB_gt[frame_idx])
            result[frame_idx] = np.array(region)
            if record_frame_diagnostics:
                x, y, w, h = previous_box
                side = math.ceil(math.sqrt(w * h) * vipt.params.search_factor)
                left = round(x + w / 2 - side / 2)
                top = round(y + h / 2 - side / 2)
                gx, gy, gw, gh = RGB_gt[frame_idx]
                covered = (max(0, min(left + side, gx + gw) - max(left, gx)) *
                           max(0, min(top + side, gy + gh) - max(top, gy)))
                outputs = tracker.last_output
                frame_diagnostics.append({
                    'frame_index': frame_idx, 'best_score': outputs['best_score'],
                    'iou': float(cal_iou(region, RGB_gt[frame_idx])),
                    'base_head_iou': (None if 'original_head_same_crop_bbox' not in outputs
                                      else float(cal_iou(outputs['original_head_same_crop_bbox'],
                                                         RGB_gt[frame_idx]))),
                    'base_head_score': outputs.get('original_head_same_crop_score'),
                    'base_head_bbox': (None if 'original_head_same_crop_bbox' not in outputs
                                       else [float(value) for value in
                                             outputs['original_head_same_crop_bbox']]),
                    'search_target_coverage': covered / max(gw * gh, 1),
                    'history_accepted': outputs['history_accepted'],
                    'history_age': outputs['history_age'],
                    'head_choice': outputs['head_choice'],
                    'selected_template_frames': outputs.get('selected_template_frames'),
                    'auxiliary_anchor_cosine': outputs.get('auxiliary_anchor_cosine'),
                    'query_anchor_cosine': outputs.get('query_anchor_cosine')})

    return RGB_gt[:len(selected_images)], result, {
        'history_updates': vipt.history_updates,
        'history_guard_rejections': vipt.history_guard_rejections,
        'multi_template_history': vipt.multi_template_history,
        'tracked_frames': max(len(selected_images) - 1, 0)}, frame_diagnostics

class OSTrack_HOT(object):
    def __init__(self, tracker, record_head_diagnostics=False):
        self.tracker = tracker
        self.record_head_diagnostics = record_head_diagnostics

    def initialize(self, image, region, semantic_template_path=None):
        self.H, self.W, _ = image.shape
        gt_bbox_np = np.array(region).astype(np.float32)
        '''Initialize STARK for specific video'''
        init_info = {'init_bbox': list(gt_bbox_np)}  # input must be (x,y,w,h)
        if semantic_template_path is not None:
            init_info['semantic_template_path'] = semantic_template_path
        self.tracker.initialize(image, init_info)

    def track(self, img_RGB, train_data_type, head_policy='generated',
              sample_ensemble=1, frame_path=None):
        '''TRACK'''
        outputs = self.tracker.track(img_RGB, info={'frame_path': frame_path},
                                     train_data_type=train_data_type,
                                     return_head_diagnostics=self.record_head_diagnostics,
                                     head_policy=head_policy,
                                     sample_ensemble=sample_ensemble)
        self.last_output = outputs
        pred_bbox = outputs['target_bbox']
        # pred_score = outputs['best_score']
        return pred_bbox



def overlap_ratio(rect1, rect2):
    '''
    Compute overlap ratio between two rects
    - rect: 1d array of [x,y,w,h] or
            2d array of N x [x,y,w,h]
    '''

    if rect1.ndim == 1:
        rect1 = rect1[None, :]
    if rect2.ndim == 1:
        rect2 = rect2[None, :]

    left = np.maximum(rect1[:, 0], rect2[:, 0])
    right = np.minimum(rect1[:, 0] + rect1[:, 2], rect2[:, 0] + rect2[:, 2])
    top = np.maximum(rect1[:, 1], rect2[:, 1])
    bottom = np.minimum(rect1[:, 1] + rect1[:, 3], rect2[:, 1] + rect2[:, 3])

    intersect = np.maximum(0, right - left) * np.maximum(0, bottom - top)
    union = rect1[:, 2] * rect1[:, 3] + rect2[:, 2] * rect2[:, 3] - intersect
    iou = np.clip(intersect / union, 0, 1)
    return iou

def cal_iou(box1, box2):
    r"""

    :param box1: x1,y1,w,h
    :param box2: x1,y1,w,h
    :return: iou
    """
    x11 = box1[0]
    y11 = box1[1]
    x21 = box1[0] + box1[2] - 1
    y21 = box1[1] + box1[3] - 1
    area_1 = (x21 - x11 + 1) * (y21 - y11 + 1)

    x12 = box2[0]
    y12 = box2[1]
    x22 = box2[0] + box2[2] - 1
    y22 = box2[1] + box2[3] - 1
    area_2 = (x22 - x12 + 1) * (y22 - y12 + 1)

    x_left = max(x11, x12)
    x_right = min(x21, x22)
    y_top = max(y11, y12)
    y_down = min(y21, y22)

    inter_area = max(x_right - x_left + 1, 0) * max(y_down - y_top + 1, 0)
    iou = inter_area / (area_1 + area_2 - inter_area)
    return iou


def cal_success(iou):
    success_all = []
    overlap_thresholds = np.arange(0, 1.05, 0.05)
    for overlap_threshold in overlap_thresholds:
        success = sum(np.array(iou) > overlap_threshold) / len(iou)
        success_all.append(success)
    return np.array(success_all)

def calAUC(gtArr,resArr,video_dir_arr,lent):
    # ------------ starting evaluation  -----------
    success_all_video = []
    for idx in range(lent):
        result_boxes = resArr[idx]
        result_boxes_gt = gtArr[idx]
        result_boxes_gt = [np.array(box) for box in result_boxes_gt]
        iou = list(map(cal_iou, result_boxes, result_boxes_gt))
        success = cal_success(iou)
        auc = np.mean(success)
        success_all_video.append(success)
        print ('video = ',video_dir_arr[idx],' , auc = ',auc)
    mean_auc = float(np.mean(success_all_video))
    print('np.mean(success_all_video) = ', mean_auc)
    return mean_auc

def save_txt_results(video_name, detRes, epoch_type, mode_type, result_dir=None):
    dstRootDir = result_dir or '../results/'+epoch_type
    if not os.path.exists(dstRootDir):
        os.makedirs(dstRootDir)
    savename = mode_type+'-'+video_name+'.txt'

    f = open(os.path.join(dstRootDir, savename), 'w')

    for data in detRes:
        for dd in data:
            f.write(str(dd))
            f.write('\t')
        f.write('\n')
    f.close()

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Run tracker on RGBE dataset.')
    parser.add_argument('--yaml_name', type=str, default='deep_all', help='Name of tracking method.')
    parser.add_argument('--dataset_name', type=str, default='HOT23VAL', help='Name of dataset (HOT23VAL, HOT23TEST).')
    parser.add_argument('--threads', default=2, type=int, help='Number of threads')
    parser.add_argument('--num_gpus', default=1, type=int, help='Number of gpus')
    parser.add_argument('--mode', default='parallel', type=str, help='running mode: [sequential , parallel]')
    parser.add_argument('--debug', default=0, type=int, help='to vis tracking results')
    parser.add_argument('--epoch', default=60, type=int, help='to vis tracking results')
    parser.add_argument('--video', type=str, default='', help='Sequence name for debug.')
    parser.add_argument('--model_path', type=str, default='')
    parser.add_argument('--data_path', type=str, default='')
    parser.add_argument('--result_dir', type=str, default=None)
    parser.add_argument('--metrics_file', type=str, default=None)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--box_clip_margin', type=float, default=0,
                        help='Minimum predicted box width and height after clipping; 0 disables the 10-pixel floor')
    parser.add_argument('--metric_box_scale', type=float, default=1,
                        help='Multiply both saved predictions and evaluation GT by this factor after tracking')
    parser.add_argument('--max_frames', type=int, default=0,
                        help='Track only the first N frames per sequence; 0 means all frames')
    parser.add_argument('--head_policy', choices=['generated', 'original', 'score_gate'],
                        default='generated')
    parser.add_argument('--sample_ensemble', type=int, default=1,
                        help='Average N independent generated features before the tracking head')
    parser.add_argument('--temporal_ablation',
                        choices=['configured', 'first_only', 'history', 'history_state',
                                 'spatiotemporal'],
                        default='configured')
    parser.add_argument('--history_guard', action='store_true',
                        help='Use a same-noise first-frame candidate to reject divergent history predictions')
    parser.add_argument('--multi_template_history', choices=['configured', 'predicted', 'first_only'],
                        default='configured', help='Use the config protocol, predicted history, or first template')
    parser.add_argument('--multi_template_query', choices=['recurrent', 'reset'],
                        default='recurrent', help='Propagate the learned query or reset it each frame')
    parser.add_argument('--record_frame_diagnostics', action='store_true',
                        help='Write per-frame score, search coverage and IoU JSONL files')
    args = parser.parse_args()
    if args.max_frames < 0:
        parser.error('--max_frames must be nonnegative')
    if args.sample_ensemble < 1:
        parser.error('--sample_ensemble must be positive')
    if args.box_clip_margin < 0 or not np.isfinite(args.box_clip_margin):
        parser.error('--box_clip_margin must be finite and nonnegative')
    if args.metric_box_scale <= 0 or not np.isfinite(args.metric_box_scale):
        parser.error('--metric_box_scale must be finite and positive')
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    yaml_name = args.yaml_name
    dataset_name = args.dataset_name
    cur_dir = abspath(dirname(__file__))
    ## path initialization
    seq_list = None
    seq_home = args.data_path 
    seq_list = [name for name in os.listdir(seq_home) if os.path.isdir(join(seq_home, name))]
    seq_list.sort()
    if args.video:
        if args.video not in seq_list:
            raise ValueError(f"Sequence {args.video} not found in {seq_home}")
        seq_list = [args.video]
    print ('seq_list = ', seq_list)

    if dataset_name == 'IMEC16':
        mode_type = 'vis'  # IMEC16 has 16 spectral bands (4x4 mosaic).
    elif dataset_name == 'IMEC25':
        mode_type = 'nir'  # IMEC25 has 25 spectral bands (5x5 mosaic).
    elif seq_home.find('VIS') != -1:
        mode_type = 'vis'
    elif seq_home.find('RedNIR') != -1:
        mode_type = 'rednir'
    elif seq_home.find('NIR') != -1:
        mode_type = 'nir'
    else:
        raise Exception
    print ('mode_type = ', mode_type)

    start = time.time()
    detArr = []
    gtArr = []
    tmp_vds_arr = []
    history_diagnostics = {}

    if False and args.mode == 'parallel':
        sequence_list = [(s, seq_home, dataset_name, args.yaml_name, args.num_gpus,
                          args.debug, args.epoch, args.model_path, mode_type,
                          args.max_frames, args.head_policy, args.sample_ensemble,
                          args.temporal_ablation, args.history_guard,
                          args.multi_template_history, args.multi_template_query,
                          args.record_frame_diagnostics, args.box_clip_margin)
                         for s in seq_list]
        multiprocessing.set_start_method('spawn', force=True)
        with multiprocessing.Pool(processes=args.threads) as pool:
            pool.starmap(run_sequence, sequence_list)
    else:
        sequence_list = [(s, seq_home, dataset_name, args.yaml_name, args.num_gpus,
                          args.debug, args.epoch, args.model_path, mode_type,
                          args.max_frames, args.head_policy, args.sample_ensemble,
                          args.temporal_ablation, args.history_guard,
                          args.multi_template_history, args.multi_template_query,
                          args.record_frame_diagnostics, args.box_clip_margin)
                         for s in seq_list]
        for seqlist in sequence_list[:]:
            RGB_gt, detRes, history_stats, frame_records = run_sequence(*seqlist)
            history_diagnostics[seqlist[0]] = history_stats
            if args.record_frame_diagnostics:
                diagnostic_dir = join(args.result_dir or 'save_res', 'diagnostics')
                os.makedirs(diagnostic_dir, exist_ok=True)
                with open(join(diagnostic_dir, seqlist[0] + '.jsonl'), 'w') as stream:
                    for record in frame_records:
                        stream.write(json.dumps(record) + '\n')
            print('history_updates =', seqlist[0], history_stats['history_updates'])
            metric_predictions = detRes * args.metric_box_scale
            metric_truth = np.asarray(RGB_gt, dtype=np.float64) * args.metric_box_scale
            save_txt_results(seqlist[0], metric_predictions, 'save_res', mode_type, args.result_dir)
            overlap_arr = []
            for cnt in range(len(detRes)):
                overlap_arr.append(overlap_ratio(np.array(RGB_gt[cnt]), np.array(detRes[cnt]))[0])
            detArr.append(metric_predictions)
            gtArr.append(metric_truth)
            tmp_vds_arr.append(seqlist[0])
            print ('video_dir_arr = ',seqlist[0],' , overlap_arr = ',np.array(overlap_arr).mean())
    mean_auc = calAUC(gtArr,detArr,tmp_vds_arr,len(tmp_vds_arr))
    if args.metrics_file:
        per_sequence = {}
        severe_sequences = 0
        severe_frames = 0
        total_frames = 0
        for name, truth, prediction in zip(tmp_vds_arr, gtArr, detArr):
            ious = np.array([cal_iou(pred, target) for pred, target in zip(prediction, truth)])
            per_sequence[name] = float(np.mean(cal_success(ious)))
            low = ious < 0.1
            severe_sequences += any(bool(np.all(low[i:i + 3]))
                                    for i in range(max(len(low) - 2, 0)))
            severe_frames += int(low.sum())
            total_frames += len(low)
        os.makedirs(os.path.dirname(abspath(args.metrics_file)), exist_ok=True)
        with open(args.metrics_file, 'w') as f:
            json.dump({'config': yaml_name, 'dataset': dataset_name,
                       'box_clip_margin': args.box_clip_margin,
                       'metric_box_scale': args.metric_box_scale,
                       'metric_gt_protocol': ('scale * floor(raw_gt / 5)' if dataset_name == 'IMEC25'
                                              else 'scale * evaluation_gt'),
                       'domain': dataset_name if dataset_name in ('IMEC16', 'IMEC25') else mode_type,
                       'checkpoint': args.model_path,
                       'multi_template_history': next(iter(history_diagnostics.values()))[
                           'multi_template_history'] if history_diagnostics else args.multi_template_history,
                       'multi_template_query': args.multi_template_query,
                       'sequences': len(tmp_vds_arr), 'auc': mean_auc, 'seed': args.seed,
                       'per_sequence_auc': per_sequence,
                       'history_diagnostics': history_diagnostics,
                       'severe_drift_sequence_rate': severe_sequences / max(len(tmp_vds_arr), 1),
                       'severe_drift_frame_rate': severe_frames / max(total_frames, 1),
                       'severe_drift_definition': 'three consecutive frames with IoU < 0.1'}, f, indent=2)
    print(f"Totally cost {time.time()-start} seconds!")

