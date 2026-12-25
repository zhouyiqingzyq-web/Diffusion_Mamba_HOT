import pdb
import random
import torch.utils.data
from lib.utils import TensorDict
import numpy as np


def no_processing(data):
    return data


class TrackingSampler(torch.utils.data.Dataset):
    """ Class responsible for sampling frames from training sequences to form batches. 

    The sampling is done in the following ways. First a dataset is selected at random. Next, a sequence is selected
    from that dataset. A base frame is then sampled randomly from the sequence. Next, a set of 'train frames' and
    'test frames' are sampled from the sequence from the range [base_frame_id - max_gap, base_frame_id]  and
    (base_frame_id, base_frame_id + max_gap] respectively. Only the frames in which the target is visible are sampled.
    If enough visible frames are not found, the 'max_gap' is increased gradually till enough frames are found.

    The sampled frames are then passed through the input 'processing' function for the necessary processing-
    """

    def __init__(self, datasets, p_datasets, samples_per_epoch, max_gap,
                 num_search_frames, num_template_frames=1, processing=no_processing, frame_sample_mode='causal',
                 train_cls=False, pos_prob=0.5, internal_batch_size=32,
                 initial_gap=5, max_step_gap=8, early_clip_prob=0.3):
        """
        args:
            datasets - List of datasets to be used for training
            p_datasets - List containing the probabilities by which each dataset will be sampled
            samples_per_epoch - Number of training samples per epoch
            max_gap - Maximum gap, in frame numbers, between the train frames and the test frames.
            num_search_frames - Number of search frames to sample.
            num_template_frames - Number of template frames to sample.
            processing - An instance of Processing class which performs the necessary processing of the data.
            frame_sample_mode - Either 'causal' or 'interval'. If 'causal', then the test frames are sampled in a causally,
                                otherwise randomly within the interval.
        """
        self.datasets = datasets
        self.train_cls = train_cls  # whether we are training classification
        self.pos_prob = pos_prob  # probability of sampling positive class when making classification

        # If p not provided, sample uniformly from all videos
        if p_datasets is None:
            p_datasets = [len(d) for d in self.datasets]

        # Preserve the original three-domain HOT2023 weighting. A single
        # IMEC25 dataset uses its configured ratio instead of three weights.
        if len(self.datasets) == 3 and len(p_datasets) == 1:
            p_datasets = [19205, 8161, 6389]
        if len(p_datasets) != len(self.datasets) or any(x <= 0 for x in p_datasets):
            raise ValueError('Sampling weights must match the training datasets')
        p_total = sum(p_datasets)
        self.p_datasets = [x / p_total for x in p_datasets]

        self.samples_per_epoch = samples_per_epoch
        self.max_gap = max_gap
        self.num_search_frames = num_search_frames
        self.num_template_frames = num_template_frames
        self.processing = processing
        self.frame_sample_mode = frame_sample_mode
        self.internal_batch_size = internal_batch_size
        self.initial_gap = int(initial_gap)
        self.max_step_gap = int(max_step_gap)
        self.early_clip_prob = float(early_clip_prob)
        if self.initial_gap < 1 or self.max_step_gap < 1:
            raise ValueError('Temporal sample gaps must be positive')
        if not 0 <= self.early_clip_prob <= 1:
            raise ValueError('Early clip probability must be in [0, 1]')

    def __len__(self):
        return self.samples_per_epoch

    def _sample_visible_ids(self, visible, num_ids=1, min_id=None, max_id=None,
                            allow_invisible=False, force_invisible=False):
        """ Samples num_ids frames between min_id and max_id for which target is visible

        args:
            visible - 1d Tensor indicating whether target is visible for each frame
            num_ids - number of frames to be samples
            min_id - Minimum allowed frame number
            max_id - Maximum allowed frame number

        returns:
            list - List of sampled frame numbers. None if not sufficient visible frames could be found.
        """
        if num_ids == 0:
            return []
        if min_id is None or min_id < 0:
            min_id = 0
        if max_id is None or max_id > len(visible):
            max_id = len(visible)
        # get valid ids
        if force_invisible:
            valid_ids = [i for i in range(min_id, max_id) if not visible[i]]
        else:
            if allow_invisible:
                valid_ids = [i for i in range(min_id, max_id)]
            else:
                valid_ids = [i for i in range(min_id, max_id) if visible[i]]

        # No visible ids
        if len(valid_ids) == 0:
            return None

        return random.choices(valid_ids, k=num_ids)

    def __getitem__(self, index):
        if self.train_cls:
            return self.getitem_cls()
        else:
            return self.getitem()

    def getitem(self):
        """
        returns:
            TensorDict - dict containing all the data blocks
        """
        valid = False

        while not valid:
            # Random select a domain
            dataset = random.choices(self.datasets, self.p_datasets)[0]
            is_video_dataset = dataset.is_video_sequence()

            # sample a sequence from the given dataset
            select_data_arr = []
            batch_size_num = self.internal_batch_size
            for batch_id in range(batch_size_num):
                seq_id, visible, seq_info_dict = self.sample_seq_from_dataset(dataset, is_video_dataset)
                if is_video_dataset:
                    template_frame_ids = None
                    search_frame_ids = None
                    gap_increase = 0

                    if self.frame_sample_mode == 'causal':
                        while search_frame_ids is None:
                            base_frame_id = self._sample_visible_ids(visible, num_ids=1, min_id=self.num_template_frames - 1,
                                                                     max_id=len(visible) - self.num_search_frames)
                            prev_frame_ids = self._sample_visible_ids(visible, num_ids=self.num_template_frames - 1,
                                                                      min_id=base_frame_id[0] - self.max_gap - gap_increase,
                                                                      max_id=base_frame_id[0])
                            if prev_frame_ids is None:
                                gap_increase += 5
                                continue
                            
                            template_frame_ids = base_frame_id + prev_frame_ids
                            search_frame_ids = self._sample_visible_ids(visible, min_id=template_frame_ids[0] + 1,
                                                                      max_id=template_frame_ids[0] + self.max_gap + gap_increase,
                                                                      num_ids=self.num_search_frames)
                            gap_increase += 5

                    elif self.frame_sample_mode in ('ordered_pair', 'ordered_clip'):
                        if self.num_template_frames != 1 or self.num_search_frames < 2 or \
                                (self.frame_sample_mode == 'ordered_pair' and self.num_search_frames != 2):
                            raise ValueError('ordered temporal sampling needs one template and at least two searches')
                        for _ in range(100):
                            initial_ids = [i for i in range(len(visible)) if bool(visible[i])]
                            count = self.num_search_frames
                            valid_starts = ([i for i in range(initial_ids[0] + 1,
                                                             len(visible) - count + 1)
                                             if all(bool(visible[j]) for j in range(i, i + count))]
                                            if initial_ids else [])
                            if valid_starts:
                                break
                            seq_id, visible, seq_info_dict = self.sample_seq_from_dataset(dataset, is_video_dataset)
                        if not valid_starts:
                            raise RuntimeError("Could not sample an ordered visible pair")
                        start = random.choice(valid_starts)
                        template_frame_ids = [initial_ids[0]]
                        search_frame_ids = list(range(start, start + count))
                    elif self.frame_sample_mode == 'odtrack_ordered':
                        if self.num_template_frames not in (1, 3) or self.num_search_frames not in (2, 4):
                            raise ValueError('Direct temporal sampling requires 1/3 templates and 2/4 searches')
                        selected = None
                        for attempt in range(100):
                            if attempt:
                                seq_id, visible, seq_info_dict = self.sample_seq_from_dataset(
                                    dataset, is_video_dataset)
                            valid_ids = [i for i in range(len(visible)) if bool(visible[i])]
                            if len(valid_ids) < 2:
                                continue
                            first = (valid_ids[0] if self.num_template_frames == 1 or
                                     random.random() < self.early_clip_prob
                                     else random.choice(valid_ids[:-1]))
                            candidates = [i for i in valid_ids if first < i <= first + self.max_gap]
                            if not candidates:
                                continue
                            if self.num_template_frames == 1:
                                # Static first-frame image; only the detached
                                # backbone query propagates across the searches.
                                selected = ([first], sorted(random.choices(
                                    candidates, k=self.num_search_frames)))
                            elif self.num_search_frames == 2:
                                # Preserve the original 3+2 ODTrack-style distribution.
                                drawn = sorted(random.choices(candidates, k=4))
                                selected = ([first, *drawn[:2]], drawn[2:])
                            else:
                                # ODTrack-style replacement sampling: sort each
                                # group, allow repeats, and draw every search after
                                # the latest annotated template. No per-step cap.
                                z1, z2 = sorted(random.choices(candidates, k=2))
                                search_candidates = [i for i in valid_ids
                                                     if z2 < i <= z2 + self.max_gap]
                                if not search_candidates:
                                    continue
                                searches = sorted(random.choices(search_candidates, k=4))
                                selected = ([first, z1, z2], searches)
                            break
                        if selected is None:
                            raise RuntimeError('Could not sample a visible direct temporal clip')
                        template_frame_ids, search_frame_ids = selected
                    elif self.frame_sample_mode in ('ordered_multi_template',
                                                    'ordered_multi_template_predicted'):
                        if self.num_template_frames != 3 or self.num_search_frames != 4:
                            raise ValueError('Ordered multi-template training requires 3 templates and 4 searches')
                        selected = None
                        for attempt in range(100):
                            if attempt:
                                seq_id, visible, seq_info_dict = self.sample_seq_from_dataset(
                                    dataset, is_video_dataset)
                            valid_ids = [i for i in range(len(visible)) if bool(visible[i])]
                            if len(valid_ids) < 5:
                                continue
                            first = valid_ids[0]
                            possible = [i for i in valid_ids[1:] if i <= first + self.max_gap]
                            if not possible:
                                continue
                            # Early clips reproduce inference when the history has
                            # fewer than two distinct templates.
                            early = random.random() < self.early_clip_prob
                            x0 = random.choice(possible[:min(3, len(possible))] if early else possible)
                            searches = [x0]
                            for _ in range(3):
                                later = [i for i in valid_ids if searches[-1] < i <=
                                         searches[-1] + self.max_step_gap]
                                if not later:
                                    break
                                searches.append(random.choice(later))
                            if len(searches) != 4:
                                continue
                            history = [i for i in valid_ids if first < i < x0]
                            if len(history) >= 2:
                                last = len(history) - 1
                                z1 = history[round(last * 0.25)]
                                z2 = history[round(last * 0.75)]
                                if z1 == z2:
                                    z1, z2 = history[0], history[-1]
                            elif len(history) == 1:
                                z1, z2 = first, history[0]
                            else:
                                z1 = z2 = first
                            selected = ([first, z1, z2], searches)
                            break
                        if selected is None:
                            raise RuntimeError('Could not sample an ordered 3+4 clip')
                        template_frame_ids, search_frame_ids = selected
                    elif self.frame_sample_mode == 'causal_predicted':
                        if self.num_template_frames != 1 or self.num_search_frames < 2:
                            raise ValueError('Prediction-driven clips need one template and at least two searches')
                        # Follow the official causal sampler in drawing a random
                        # visible template and later visible searches. Unlike the
                        # official independent draws, close the loop in actual
                        # time order without duplicate frames.
                        selected = None
                        for attempt in range(100):
                            if attempt:
                                seq_id, visible, seq_info_dict = self.sample_seq_from_dataset(
                                    dataset, is_video_dataset)
                            anchors = [i for i in range(len(visible) - 1) if bool(visible[i])]
                            if not anchors:
                                continue
                            anchor = random.choice(anchors)
                            limit = min(len(visible), anchor + self.max_gap + 1)
                            initial = [i for i in range(anchor + 1,
                                                        min(limit, anchor + self.initial_gap + 1))
                                       if bool(visible[i])]
                            if not initial:
                                continue
                            searches = [random.choice(initial)]
                            for _ in range(self.num_search_frames - 1):
                                later = [i for i in range(searches[-1] + 1,
                                                          min(limit, searches[-1] + self.max_step_gap + 1))
                                         if bool(visible[i])]
                                if not later:
                                    break
                                searches.append(random.choice(later))
                            if len(searches) == self.num_search_frames:
                                selected = ([anchor], searches)
                                break
                        if selected is None:
                            raise RuntimeError('Could not sample a causal prediction clip')
                        template_frame_ids, search_frame_ids = selected
                    elif self.frame_sample_mode == "trident" or self.frame_sample_mode == "trident_pro":
                        template_frame_ids, search_frame_ids = self.get_frame_ids_trident(visible)
                    elif self.frame_sample_mode == "stark":
                        template_frame_ids, search_frame_ids = self.get_frame_ids_stark(visible, seq_info_dict["valid"])
                    else:
                        raise ValueError("Illegal frame sample mode")
                else:
                    # In case of image dataset, just repeat the image to generate synthetic video
                    template_frame_ids = [1] * self.num_template_frames
                    search_frame_ids = [1] * self.num_search_frames
                try:
                    template_frames, template_anno, meta_obj_train = dataset.get_frames(seq_id, template_frame_ids, seq_info_dict)
                    if self.frame_sample_mode in ('causal_predicted',
                                                  'ordered_multi_template_predicted'):
                        # Search images are loaded just in time by the actor,
                        # after it knows the preceding predicted box.
                        search_frames = [None] * len(search_frame_ids)
                        search_anno = {'bbox': [seq_info_dict['bbox'][frame_id].clone()
                                                for frame_id in search_frame_ids]}
                        meta_obj_test = meta_obj_train
                    else:
                        search_frames, search_anno, meta_obj_test = dataset.get_frames(
                            seq_id, search_frame_ids, seq_info_dict)
                    data = TensorDict({'template_images': template_frames,
                                       'template_anno': template_anno['bbox'],
                                       'search_images': search_frames,
                                       'search_anno': search_anno['bbox'],
                                       'dataset': dataset.get_name(),
                                       'test_class': meta_obj_test.get('object_class_name')})
                    if self.frame_sample_mode in ('ordered_multi_template', 'odtrack_ordered',
                                                  'ordered_multi_template_predicted'):
                        data['template_frame_ids'] = torch.tensor(template_frame_ids)
                        data['search_frame_ids'] = torch.tensor(search_frame_ids)
                    data = self.processing(data)
                    if (self.frame_sample_mode == 'odtrack_ordered' and
                            hasattr(dataset, 'get_frame_paths')):
                        data['semantic_template_path'] = dataset.get_frame_paths(
                            seq_id, template_frame_ids[0])[0]
                        data['search_rgb_paths'] = [dataset.get_frame_paths(
                            seq_id, frame_id)[0] for frame_id in search_frame_ids]
                    if self.frame_sample_mode in ('causal_predicted',
                                                  'ordered_multi_template_predicted'):
                        if not hasattr(dataset, 'get_frame_paths'):
                            raise ValueError('Prediction-driven sampling needs source frame paths')
                        paths = [dataset.get_frame_paths(seq_id, frame_id)
                                 for frame_id in search_frame_ids]
                        data['search_rgb_paths'] = [item[0] for item in paths]
                        data['search_hsi_paths'] = [item[1] for item in paths]
                        data['search_domain'] = dataset.cur_modalName
                        if self.frame_sample_mode == 'causal_predicted':
                            data['template_frame_id'] = torch.tensor(template_frame_ids)
                        data['search_frame_ids'] = torch.tensor(search_frame_ids)
                    select_data_arr.append(data)
                    valid = data['valid']
                except:
                    valid = False
                    raise Exception

            final_data = select_data_arr[0]
            template_img_arr = []
            template_anno_arr = []
            search_img_arr = []
            search_anno_arr = []
            template_full_arr = []
            template_frame_id_arr = []
            search_frame_ids_arr = []

            for select_data in select_data_arr:
                template_img_arr.append(select_data['template_images'].unsqueeze(1))
                template_anno_arr.append(select_data['template_anno'].unsqueeze(1))
                search_img_arr.append(select_data['search_images'].unsqueeze(1))
                search_anno_arr.append(select_data['search_anno'].unsqueeze(1))
                if self.frame_sample_mode in ('causal_predicted',
                                              'ordered_multi_template_predicted'):
                    template_full_arr.append(select_data['template_anno_full'].unsqueeze(1))
                    template_key = ('template_frame_ids' if self.frame_sample_mode ==
                                    'ordered_multi_template_predicted' else 'template_frame_id')
                    template_frame_id_arr.append(select_data[template_key].unsqueeze(1))
                    search_frame_ids_arr.append(select_data['search_frame_ids'].unsqueeze(1))
                elif self.frame_sample_mode in ('ordered_multi_template', 'odtrack_ordered'):
                    template_frame_id_arr.append(select_data['template_frame_ids'].unsqueeze(1))
                    search_frame_ids_arr.append(select_data['search_frame_ids'].unsqueeze(1))
            final_data['template_images'] = torch.cat(template_img_arr, dim=1)
            final_data['template_anno'] = torch.cat(template_anno_arr, dim=1)
            final_data['search_images'] = torch.cat(search_img_arr, dim=1)
            final_data['search_anno'] = torch.cat(search_anno_arr, dim=1)
            if self.frame_sample_mode in ('causal_predicted',
                                          'ordered_multi_template_predicted'):
                final_data['template_anno_full'] = torch.cat(template_full_arr, dim=1)
                template_key = ('template_frame_ids' if self.frame_sample_mode ==
                                'ordered_multi_template_predicted' else 'template_frame_id')
                final_data[template_key] = torch.cat(template_frame_id_arr, dim=1)
                final_data['search_frame_ids'] = torch.cat(search_frame_ids_arr, dim=1)
                for key in ('search_rgb_paths', 'search_hsi_paths'):
                    final_data[key] = [[sample[key][frame]
                                        for sample in select_data_arr]
                                       for frame in range(self.num_search_frames)]
            elif self.frame_sample_mode in ('ordered_multi_template', 'odtrack_ordered'):
                final_data['template_frame_ids'] = torch.cat(template_frame_id_arr, dim=1)
                final_data['search_frame_ids'] = torch.cat(search_frame_ids_arr, dim=1)
                if all('semantic_template_path' in sample for sample in select_data_arr):
                    final_data['semantic_template_path'] = [
                        sample['semantic_template_path'] for sample in select_data_arr]
                if all('search_rgb_paths' in sample for sample in select_data_arr):
                    final_data['search_rgb_paths'] = [[
                        sample['search_rgb_paths'][frame]
                        for sample in select_data_arr]
                        for frame in range(self.num_search_frames)]

            return final_data

    def getitem_cls(self):
        # get data for classification
        """
        args:
            index (int): Index (Ignored since we sample randomly)
            aux (bool): whether the current data is for auxiliary use (e.g. copy-and-paste)

        returns:
            TensorDict - dict containing all the data blocks
        """
        valid = False
        label = None
        while not valid:
            # Select a dataset
            dataset = random.choices(self.datasets, self.p_datasets)[0]

            is_video_dataset = dataset.is_video_sequence()

            # sample a sequence from the given dataset
            seq_id, visible, seq_info_dict = self.sample_seq_from_dataset(dataset, is_video_dataset)
            # sample template and search frame ids
            if is_video_dataset:
                if self.frame_sample_mode in ["trident", "trident_pro"]:
                    template_frame_ids, search_frame_ids = self.get_frame_ids_trident(visible)
                elif self.frame_sample_mode == "stark":
                    template_frame_ids, search_frame_ids = self.get_frame_ids_stark(visible, seq_info_dict["valid"])
                else:
                    raise ValueError("illegal frame sample mode")
            else:
                # In case of image dataset, just repeat the image to generate synthetic video
                template_frame_ids = [1] * self.num_template_frames
                search_frame_ids = [1] * self.num_search_frames
            try:
                # "try" is used to handle trackingnet data failure
                # get images and bounding boxes (for templates)
                template_frames, template_anno, meta_obj_train = dataset.get_frames(seq_id, template_frame_ids,
                                                                                    seq_info_dict)
                H, W, _ = template_frames[0].shape
                template_masks = template_anno['mask'] if 'mask' in template_anno else [torch.zeros(
                    (H, W))] * self.num_template_frames
                # get images and bounding boxes (for searches)
                # positive samples
                if random.random() < self.pos_prob:
                    label = torch.ones(1,)
                    search_frames, search_anno, meta_obj_test = dataset.get_frames(seq_id, search_frame_ids, seq_info_dict)
                    search_masks = search_anno['mask'] if 'mask' in search_anno else [torch.zeros(
                        (H, W))] * self.num_search_frames
                # negative samples
                else:
                    label = torch.zeros(1,)
                    if is_video_dataset:
                        search_frame_ids = self._sample_visible_ids(visible, num_ids=1, force_invisible=True)
                        if search_frame_ids is None:
                            search_frames, search_anno, meta_obj_test = self.get_one_search()
                        else:
                            search_frames, search_anno, meta_obj_test = dataset.get_frames(seq_id, search_frame_ids,
                                                                                           seq_info_dict)
                            search_anno["bbox"] = [self.get_center_box(H, W)]
                    else:
                        search_frames, search_anno, meta_obj_test = self.get_one_search()
                    H, W, _ = search_frames[0].shape
                    search_masks = search_anno['mask'] if 'mask' in search_anno else [torch.zeros(
                        (H, W))] * self.num_search_frames

                data = TensorDict({'template_images': template_frames,
                                   'template_anno': template_anno['bbox'],
                                   'template_masks': template_masks,
                                   'search_images': search_frames,
                                   'search_anno': search_anno['bbox'],
                                   'search_masks': search_masks,
                                   'dataset': dataset.get_name(),
                                   'test_class': meta_obj_test.get('object_class_name')})

                # make data augmentation
                data = self.processing(data)
                # add classification label
                data["label"] = label
                # check whether data is valid
                valid = data['valid']
            except:
                valid = False

        return data

    def get_center_box(self, H, W, ratio=1/8):
        cx, cy, w, h = W/2, H/2, W * ratio, H * ratio
        return torch.tensor([int(cx-w/2), int(cy-h/2), int(w), int(h)])

    def sample_seq_from_dataset(self, dataset, is_video_dataset):

        # Sample a sequence with enough visible frames
        enough_visible_frames = False
        while not enough_visible_frames:
            # Sample a sequence
            seq_id = random.randint(0, dataset.get_num_sequences() - 1)
            # Sample frames
            seq_info_dict = dataset.get_sequence_info(seq_id)
            visible = seq_info_dict['visible']

            enough_visible_frames = visible.type(torch.int64).sum().item() > 2 * (
                    self.num_search_frames + self.num_template_frames) and len(visible) >= 20

            enough_visible_frames = enough_visible_frames or not is_video_dataset
        return seq_id, visible, seq_info_dict

    def get_one_search(self):
        # Select a dataset
        dataset = random.choices(self.datasets, self.p_datasets)[0]

        is_video_dataset = dataset.is_video_sequence()
        # sample a sequence
        seq_id, visible, seq_info_dict = self.sample_seq_from_dataset(dataset, is_video_dataset)
        # sample a frame
        if is_video_dataset:
            if self.frame_sample_mode == "stark":
                search_frame_ids = self._sample_visible_ids(seq_info_dict["valid"], num_ids=1)
            else:
                search_frame_ids = self._sample_visible_ids(visible, num_ids=1, allow_invisible=True)
        else:
            search_frame_ids = [1]
        # get the image, bounding box and other info
        search_frames, search_anno, meta_obj_test = dataset.get_frames(seq_id, search_frame_ids, seq_info_dict)

        return search_frames, search_anno, meta_obj_test

    def get_frame_ids_trident(self, visible):
        # get template and search ids in a 'trident' manner
        template_frame_ids_extra = []
        while None in template_frame_ids_extra or len(template_frame_ids_extra) == 0:
            template_frame_ids_extra = []
            # first randomly sample two frames from a video
            template_frame_id1 = self._sample_visible_ids(visible, num_ids=1)  # the initial template id
            search_frame_ids = self._sample_visible_ids(visible, num_ids=1)  # the search region id
            # get the dynamic template id
            for max_gap in self.max_gap:
                if template_frame_id1[0] >= search_frame_ids[0]:
                    min_id, max_id = search_frame_ids[0], search_frame_ids[0] + max_gap
                else:
                    min_id, max_id = search_frame_ids[0] - max_gap, search_frame_ids[0]
                if self.frame_sample_mode == "trident_pro":
                    f_id = self._sample_visible_ids(visible, num_ids=1, min_id=min_id, max_id=max_id,
                                                    allow_invisible=True)
                else:
                    f_id = self._sample_visible_ids(visible, num_ids=1, min_id=min_id, max_id=max_id)
                if f_id is None:
                    template_frame_ids_extra += [None]
                else:
                    template_frame_ids_extra += f_id

        template_frame_ids = template_frame_id1 + template_frame_ids_extra
        return template_frame_ids, search_frame_ids

    def get_frame_ids_stark(self, visible, valid):
        # get template and search ids in a 'stark' manner
        template_frame_ids_extra = []
        while None in template_frame_ids_extra or len(template_frame_ids_extra) == 0:
            template_frame_ids_extra = []
            # first randomly sample two frames from a video
            template_frame_id1 = self._sample_visible_ids(visible, num_ids=1)  # the initial template id
            search_frame_ids = self._sample_visible_ids(visible, num_ids=1)  # the search region id
            # get the dynamic template id
            for max_gap in self.max_gap:
                if template_frame_id1[0] >= search_frame_ids[0]:
                    min_id, max_id = search_frame_ids[0], search_frame_ids[0] + max_gap
                else:
                    min_id, max_id = search_frame_ids[0] - max_gap, search_frame_ids[0]
                """we require the frame to be valid but not necessary visible"""
                f_id = self._sample_visible_ids(valid, num_ids=1, min_id=min_id, max_id=max_id)
                if f_id is None:
                    template_frame_ids_extra += [None]
                else:
                    template_frame_ids_extra += f_id

        template_frame_ids = template_frame_id1 + template_frame_ids_extra
        return template_frame_ids, search_frame_ids
