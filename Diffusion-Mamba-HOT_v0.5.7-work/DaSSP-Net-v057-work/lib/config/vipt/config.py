from easydict import EasyDict as edict
import yaml

"""
Add default config for ViPT.
"""
cfg = edict()

# MODEL
cfg.MODEL = edict()
cfg.MODEL.PRETRAIN_FILE = ""
cfg.MODEL.WARM_START_FILE = ""  # load model tensors only; start a new optimizer and epoch 1
cfg.MODEL.TRAIN_FROM_SCRATCH = False  # no old project checkpoints; optional ViPT PRETRAIN_FILE
cfg.MODEL.GMMT = edict()
cfg.MODEL.GMMT.ENABLED = False
cfg.MODEL.GMMT.BASELINE_FILE = ""
cfg.MODEL.GMMT.WIDTH = 128
cfg.MODEL.GMMT.TIMESTEPS = 1000
cfg.MODEL.GMMT.SAMPLE_STEPS = 1
cfg.MODEL.GMMT.USE_SPECTRAL_CONDITION = True
cfg.MODEL.GMMT.TRAINING_MODE = "noise_loss"
cfg.MODEL.GMMT.CONDITION_CHANNELS = 128
cfg.MODEL.GMMT.CONDITION_LEVEL = "early"
cfg.MODEL.GMMT.RGB_ONLY_CONDITION = False
cfg.MODEL.GMMT.REFERENCE_FILE = ""
cfg.MODEL.GMMT.RESIDUAL_INIT_FILE = ""
cfg.MODEL.GMMT.TRAIN_TEMPORAL_DENOISER = False
cfg.MODEL.TEMPORAL = edict()
cfg.MODEL.TEMPORAL.MODE = "none"  # none, legacy modes, first_template_query, learned_query_serial_tmoe
cfg.MODEL.TEMPORAL.INIT_FILE = ""
cfg.MODEL.TEMPORAL.UPDATE_INTERVAL = 5
cfg.MODEL.TEMPORAL.MIN_SCORE = 0.25
cfg.MODEL.TEMPORAL.MAX_CENTER_SHIFT = 1.5
cfg.MODEL.TEMPORAL.MAX_SCALE_RATIO = 2.0
cfg.MODEL.TEMPORAL.MIN_RELIABILITY = 0.6
cfg.MODEL.TEMPORAL.NUM_TOKENS = 4
cfg.MODEL.TEMPORAL.PRESERVE_FIRST_TOKEN = False
cfg.MODEL.TEMPORAL.QUERY_IN_BACKBONE = False
cfg.MODEL.TEMPORAL.QUERY_TRANSFER = 'predicted_update'  # predicted_update, backbone_direct
cfg.MODEL.TEMPORAL.IMAGE_TEMPLATE_MODE = 'sampled'  # sampled GT templates or first_only
cfg.MODEL.TEMPORAL.VIT_MEMORY = True
cfg.MODEL.TEMPORAL.PROTOTYPE_MOMENTUM = 0.1  # fixed EMA, never a prediction score
cfg.MODEL.SEMANTIC = edict()
cfg.MODEL.SEMANTIC.ENABLED = False
cfg.MODEL.SEMANTIC.TEXT_DIM = 2048
cfg.MODEL.SEMANTIC.CACHE_ROOT = ''
cfg.MODEL.SEMANTIC.TEST_SPLIT = 'validation'
cfg.MODEL.SEMANTIC.TOKEN_PRIORS = False
cfg.MODEL.SEMANTIC.STRUCTURED_FUSION = False
cfg.MODEL.SEMANTIC.SERIAL_FUSION = False
cfg.MODEL.SEMANTIC.DYNAMIC_QWEN = False
cfg.MODEL.SEMANTIC.OFFLINE_FRAME_VISUAL = False
cfg.MODEL.SEMANTIC.FRAME_CACHE_ROOT = ''
cfg.MODEL.SEMANTIC.QWEN_CODE = '/data/zhouyiqing/tmp/Qwen-DasspNet'
cfg.MODEL.SEMANTIC.QWEN_MODEL = '/data/zhouyiqing/tmp/Qwen-DasspNet/weights/Qwen2.5-VL-3B-Instruct'
cfg.MODEL.SEMANTIC.QWEN_DEVICE = 'cuda:1'
cfg.MODEL.SEMANTIC.SERIAL_ADAPTER_WIDTH = 256
cfg.MODEL.SEMANTIC.SERIAL_ADAPTER_DEPTH = 2
cfg.MODEL.SEMANTIC.QUERY_STAGES = [2, 5, 8, 11]
cfg.MODEL.SEMANTIC.SPECTRAL_LOSS_WEIGHT = 0.0
cfg.MODEL.TMOE = edict()
cfg.MODEL.TMOE.ENABLED = False
cfg.MODEL.TMOE.PLACEMENT = 'parallel_qkv_mlp'  # serial_after_block, inside_trainable_transformer
cfg.MODEL.TMOE.LAST_LAYERS = 2
cfg.MODEL.TMOE.ALL_LAYERS = False
cfg.MODEL.TMOE.RANK = 8
cfg.MODEL.TMOE.NUM_EXPERTS = 4
cfg.MODEL.TMOE.ALPHA = 8.0
cfg.MODEL.TMOE.TRAINABLE_TRANSFORMER = False
cfg.MODEL.EXTRA_MERGER = False
cfg.MODEL.RETURN_INTER = False
cfg.MODEL.RETURN_STAGES = []
# Optional method extensions.  Both switches are deliberately disabled by
# default so a configuration generated before v0.5.7 follows the DaSSP/ViPT
# path byte-for-byte (apart from normal floating point nondeterminism).
cfg.MODEL.MAMBA = edict()
cfg.MODEL.MAMBA.ENABLE = False
cfg.MODEL.MAMBA.DEPTH = 2
cfg.MODEL.MAMBA.D_STATE = 16
cfg.MODEL.MAMBA.SCAN_MODE = "bidir"
cfg.MODEL.MAMBA.USE_TEMPORAL_STATE = False
cfg.MODEL.DIFFUSION = edict()
cfg.MODEL.DIFFUSION.ENABLE = False
cfg.MODEL.DIFFUSION.NUM_STEPS = 1000
cfg.MODEL.DIFFUSION.DDIM_STEPS = 2
cfg.MODEL.DIFFUSION.EARLY_EXIT_STEP = 0
cfg.MODEL.DIFFUSION.BETA_SCHEDULE = "linear"
cfg.MODEL.DIFFUSION.LOSS_WEIGHT = 0.5
cfg.MODEL.DIFFUSION.USE_FILM_COND = False
cfg.MODEL.DIFFUSION.CFG_DROP_PROB = 0.0
cfg.MODEL.DIFFUSION.CFG_SCALE = 1.0
cfg.MODEL.DIFFUSION.USE_SPEC_TEMP_GUIDE = False
cfg.MODEL.HIVIT_PRIOR = edict()
cfg.MODEL.HIVIT_PRIOR.ENABLE = False
cfg.MODEL.HIVIT_PRIOR.CKPT_PATH = ''
cfg.MODEL.HIVIT_PRIOR.NUM_GROUPS = 4
cfg.MODEL.HIVIT_PRIOR.FREEZE = True
cfg.MODEL.HIVIT_PRIOR.FUSE_INIT = 0.0
cfg.MODEL.HIVIT_PRIOR.FREEZE_RATIO = 1.0
cfg.MODEL.HIVIT_PRIOR.UNFREEZE_LAST_N_LAYERS = 0
cfg.MODEL.HIVIT_PRIOR.PROMPT_ENABLE = True
cfg.MODEL.HIVIT_PRIOR.ADAPTER_ENABLE = True
cfg.MODEL.HIVIT_PRIOR.INTERACTION_ENABLE = True
cfg.MODEL.HIVIT_PRIOR.ADAPTER_DIM = 32
cfg.MODEL.HIVIT_PRIOR.INTERACTION_HEADS = 4
cfg.MODEL.PREV_SEARCH_MEM = edict()
cfg.MODEL.PREV_SEARCH_MEM.ENABLE = False
cfg.MODEL.PREV_SEARCH_MEM.DETACH = True
cfg.MODEL.PREV_SEARCH_MEM.CONF_GATE = True
cfg.MODEL.PREV_SEARCH_MEM.FUSE_INIT = 0.0
cfg.MODEL.TEMPORAL_INTERACT = edict()
cfg.MODEL.TEMPORAL_INTERACT.ENABLE = False
cfg.MODEL.TEMPORAL_INTERACT.DEPTH = 2
cfg.MODEL.TEMPORAL_INTERACT.LAYER_INDICES = []
cfg.MODEL.TEMPORAL_INTERACT.DETACH = True
cfg.MODEL.TEMPORAL_INTERACT.CONF_GATE = True
cfg.MODEL.TEMPORAL_INTERACT.FUSE_INIT = 0.0
cfg.MODEL.TEMPORAL_INTERACT.ANCHOR_FUSE = 0.1
cfg.MODEL.BACKBONE_FREEZE = edict()
cfg.MODEL.BACKBONE_FREEZE.FREEZE_BACKBONE = True
cfg.MODEL.BACKBONE_FREEZE.FREEZE_ORIG_ADAPTERS = True
cfg.MODEL.BACKBONE_FREEZE.UNFREEZE_LAST_N_BLOCKS = 0
cfg.MODEL.HYBRID_ADAPTER = edict()
cfg.MODEL.HYBRID_ADAPTER.ENABLE = False
cfg.MODEL.HYBRID_ADAPTER.NUM_EXPERTS = 3
cfg.MODEL.HYBRID_ADAPTER.TOP_K = 1
cfg.MODEL.HYBRID_ADAPTER.MAMBA_D_STATE = 16
cfg.MODEL.HYBRID_ADAPTER.LB_LOSS_WEIGHT = 0.01
cfg.MODEL.ANTI_OVERFIT = edict()
cfg.MODEL.ANTI_OVERFIT.BAND_GROUP_DROP = 0.1
cfg.MODEL.ANTI_OVERFIT.PREV_TOKEN_DROP = 0.2
cfg.MODEL.ANTI_OVERFIT.PREV_MAP_DROP = 0.2
cfg.MODEL.ANTI_OVERFIT.DIFF_LOSS_WEIGHT = 0.3
cfg.MODEL.ANTI_OVERFIT.USE_EMA = True
cfg.MODEL.ANTI_OVERFIT.EMA_DECAY = 0.999

# MODEL.BACKBONE
cfg.MODEL.BACKBONE = edict()
cfg.MODEL.BACKBONE.TYPE = "vit_base_patch16_224"
cfg.MODEL.BACKBONE.STRIDE = 16
cfg.MODEL.BACKBONE.MID_PE = False
cfg.MODEL.BACKBONE.SEP_SEG = False
cfg.MODEL.BACKBONE.CAT_MODE = 'direct'
cfg.MODEL.BACKBONE.MERGE_LAYER = 0
cfg.MODEL.BACKBONE.ADD_CLS_TOKEN = False
cfg.MODEL.BACKBONE.CLS_TOKEN_USE_MODE = 'ignore'

cfg.MODEL.BACKBONE.CE_LOC = []
cfg.MODEL.BACKBONE.CE_KEEP_RATIO = []
cfg.MODEL.BACKBONE.CE_TEMPLATE_RANGE = 'ALL'  # choose between ALL, CTR_POINT, CTR_REC, GT_BOX

# MODEL.HEAD
cfg.MODEL.HEAD = edict()
cfg.MODEL.HEAD.TYPE = "CENTER"
cfg.MODEL.HEAD.NUM_CHANNELS = 256

# TRAIN
cfg.TRAIN = edict()
cfg.TRAIN.PROMPT = edict()
cfg.TRAIN.PROMPT.TYPE = 'vipt_deep'  # vipt_deep vipt_shaw
cfg.TRAIN.PROMPT.DATATYPE = 'all'  # VIS NIR RedNIR all
cfg.TRAIN.LR = 0.0001
cfg.TRAIN.WEIGHT_DECAY = 0.0001
cfg.TRAIN.EPOCH = 500
cfg.TRAIN.LR_DROP_EPOCH = 400
cfg.TRAIN.BATCH_SIZE = 16
cfg.TRAIN.NUM_WORKER = 8
cfg.TRAIN.OPTIMIZER = "ADAMW"
cfg.TRAIN.BACKBONE_MULTIPLIER = 0.1
cfg.TRAIN.GIOU_WEIGHT = 2.0
cfg.TRAIN.L1_WEIGHT = 5.0
cfg.TRAIN.FREEZE_LAYERS = [0, ]
cfg.TRAIN.PRINT_INTERVAL = 50
cfg.TRAIN.VAL_EPOCH_INTERVAL = 20
cfg.TRAIN.GRAD_CLIP_NORM = 0.1
cfg.TRAIN.AMP = False
cfg.TRAIN.GMMT_LOSS_WEIGHT = 1.0
cfg.TRAIN.TEMPORAL_QUALITY_WEIGHT = 0.2
cfg.TRAIN.SCRATCH_BASE_LOSS_WEIGHT = 1.0
cfg.TRAIN.SCRATCH_WARMUP_EPOCHS = 5
cfg.TRAIN.CLIP_SUPERVISION = 'last'  # includes flat_multiframe, unordered_state_all, ordered_multi_template_all
cfg.TRAIN.CLIP_LOSS_WEIGHTS = [0.25, 0.5, 0.75, 1.0]
cfg.TRAIN.GRAD_ACCUM_STEPS = 1
cfg.TRAIN.BACKBONE_CHECKPOINT = False
cfg.TRAIN.RESUME_FILE = ''  # restore model, optimizer, and epoch from a full training checkpoint
cfg.TRAIN.RESUME_LR_SCALE = 0.0  # optional LR restart after a full resume; 0 preserves checkpoint LRs
cfg.TRAIN.TMOE_LR = 2.0e-05
cfg.TRAIN.GMMT_DENOISER_LR = 2.0e-05
cfg.TRAIN.VERIFY_TMOE_GRAD = False
## TRAIN save cfgs
cfg.TRAIN.FIX_BN = True
cfg.TRAIN.SAVE_EPOCH_INTERVAL = 1 # 1 means save model each epoch
cfg.TRAIN.SAVE_LAST_N_EPOCH = 1 # besides, last n epoch model will be saved

cfg.TRAIN.CE_START_EPOCH = 20  # candidate elimination start epoch
cfg.TRAIN.CE_WARM_EPOCH = 80  # candidate elimination warm up epoch
cfg.TRAIN.DROP_PATH_RATE = 0.1  # drop path rate for ViT backbone

# TRAIN.SCHEDULER
cfg.TRAIN.SCHEDULER = edict()
cfg.TRAIN.SCHEDULER.TYPE = "step"
cfg.TRAIN.SCHEDULER.DECAY_RATE = 0.1

# DATA
cfg.DATA = edict()
cfg.DATA.SAMPLER_MODE = "causal"  # sampling methods
cfg.DATA.FALSE_COLOR_ORDER = "RGB"
cfg.DATA.EARLY_CLIP_PROB = 0.3
cfg.DATA.MEAN = [0.485, 0.456, 0.406]
cfg.DATA.STD = [0.229, 0.224, 0.225]
cfg.DATA.MAX_SAMPLE_INTERVAL = 200
cfg.DATA.INITIAL_SAMPLE_INTERVAL = 5
cfg.DATA.MAX_STEP_INTERVAL = 8
# DATA.TRAIN
cfg.DATA.TRAIN = edict()
cfg.DATA.TRAIN.DATASETS_NAME = ["LASOT", "GOT10K_vottrain"]
cfg.DATA.TRAIN.DATASETS_RATIO = [1, 1]
cfg.DATA.TRAIN.SAMPLE_PER_EPOCH = 60000
cfg.DATA.TRAIN.INTERNAL_BATCH_SIZE = 32
# DATA.VAL
cfg.DATA.VAL = edict()
cfg.DATA.VAL.DATASETS_NAME = []
cfg.DATA.VAL.DATASETS_RATIO = [1]
cfg.DATA.VAL.SAMPLE_PER_EPOCH = 10000
# DATA.SEARCH
cfg.DATA.SEARCH = edict()
cfg.DATA.SEARCH.SIZE = 320
cfg.DATA.SEARCH.FACTOR = 5.0
cfg.DATA.SEARCH.CENTER_JITTER = 4.5
cfg.DATA.SEARCH.SCALE_JITTER = 0.5
cfg.DATA.SEARCH.NUMBER = 1
# DATA.TEMPLATE
cfg.DATA.TEMPLATE = edict()
cfg.DATA.TEMPLATE.NUMBER = 1
cfg.DATA.TEMPLATE.SIZE = 128
cfg.DATA.TEMPLATE.FACTOR = 2.0
cfg.DATA.TEMPLATE.CENTER_JITTER = 0
cfg.DATA.TEMPLATE.SCALE_JITTER = 0

# TEST
cfg.TEST = edict()
cfg.TEST.TEMPLATE_FACTOR = 2.0
cfg.TEST.TEMPLATE_SIZE = 128
cfg.TEST.SEARCH_FACTOR = 5.0
cfg.TEST.SEARCH_SIZE = 320
cfg.TEST.EPOCH = 500
cfg.TEST.USE_EMA = False


def _edict2dict(dest_dict, src_edict):
    if isinstance(dest_dict, dict) and isinstance(src_edict, dict):
        for k, v in src_edict.items():
            if not isinstance(v, edict):
                dest_dict[k] = v
            else:
                dest_dict[k] = {}
                _edict2dict(dest_dict[k], v)
    else:
        return


def gen_config(config_file):
    cfg_dict = {}
    _edict2dict(cfg_dict, cfg)
    with open(config_file, 'w') as f:
        yaml.dump(cfg_dict, f, default_flow_style=False)


def _update_config(base_cfg, exp_cfg):
    if isinstance(base_cfg, dict) and isinstance(exp_cfg, edict):
        for k, v in exp_cfg.items():
            if k in base_cfg:
                if not isinstance(v, dict):
                    base_cfg[k] = v
                else:
                    _update_config(base_cfg[k], v)
            else:
                raise ValueError("{} not exist in config.py".format(k))
    else:
        return


def update_config_from_file(filename, base_cfg=None):
    exp_config = None
    with open(filename) as f:
        exp_config = edict(yaml.safe_load(f))
        if base_cfg is not None:
            _update_config(base_cfg, exp_config)
        else:
            _update_config(cfg, exp_config)
