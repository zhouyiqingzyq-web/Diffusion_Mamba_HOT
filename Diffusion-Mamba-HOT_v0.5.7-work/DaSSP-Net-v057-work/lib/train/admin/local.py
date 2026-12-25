class EnvironmentSettings:
    def __init__(self):
        self.workspace_dir = '/data/zhouyiqing/tmp/HyperDasspSMP/DaSSP-Net'    # Base directory for saving network checkpoints.
        self.tensorboard_dir = '/data/zhouyiqing/tmp/HyperDasspSMP/DaSSP-Net/tensorboard'    # Directory for tensorboard files.
        self.pretrained_networks = '/data/zhouyiqing/tmp/HyperDasspSMP/DaSSP-Net/pretrained_model'
        self.hsi_dir = '/data/zhouyiqing/tmp/OSTrack/OSTrack-main/data/HOT2023/training'
        self.imec25_train_dir = '/data/zhouyiqing/tmp/OSTrack/OSTrack-main/data/IMEC25Dataset/train'
        self.got10k_val_dir = '/data/zhouyiqing/tmp/OSTrack/OSTrack-main/data/got10k/val'
        self.lasot_lmdb_dir = '/data/zhouyiqing/tmp/OSTrack/OSTrack-main/data/lasot_lmdb'
        self.got10k_lmdb_dir = '/data/zhouyiqing/tmp/OSTrack/OSTrack-main/data/got10k_lmdb'
        self.trackingnet_lmdb_dir = '/data/zhouyiqing/tmp/OSTrack/OSTrack-main/data/trackingnet_lmdb'
        self.coco_lmdb_dir = '/data/zhouyiqing/tmp/OSTrack/OSTrack-main/data/coco_lmdb'
        self.coco_dir = '/data/zhouyiqing/tmp/OSTrack/OSTrack-main/data/coco'
        self.lasot_dir = '/data/zhouyiqing/tmp/OSTrack/OSTrack-main/data/lasot'
        self.got10k_dir = '/data/zhouyiqing/tmp/OSTrack/OSTrack-main/data/got10k/train'
        self.trackingnet_dir = '/data/zhouyiqing/tmp/OSTrack/OSTrack-main/data/trackingnet'
        self.depthtrack_dir = '/data/zhouyiqing/tmp/OSTrack/OSTrack-main/data/depthtrack/train'
        self.lasher_dir = '/data/zhouyiqing/tmp/OSTrack/OSTrack-main/data/lasher/trainingset'
        self.visevent_dir = '/data/zhouyiqing/tmp/OSTrack/OSTrack-main/data/visevent/train'
