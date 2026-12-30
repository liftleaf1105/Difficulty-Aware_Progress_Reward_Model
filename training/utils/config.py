import os
import yaml
from yacs.config import CfgNode as CN

_C = CN()

# Base config files
_C.BASE = ['']

# -----------------------------------------------------------------------------
# Data settings
# -----------------------------------------------------------------------------
_C.DATA = CN()
_C.DATA.ROOT = None
_C.DATA.TRAIN_FILE = None
_C.DATA.VAL_FILE = None
_C.DATA.INPUT_SIZE = 224
_C.DATA.NUM_FRAMES = 8
_C.DATA.NUM_FRAMES_CLIP = 8
_C.DATA.CLIP_FRAME_STEP = 2
_C.DATA.USE_ORDER = False
_C.DATA.NUM_CLIPS = 4
_C.DATA.NUM_CLIPS_VAL = 5
_C.DATA.WEIGHTED_SAMPLE = True
# 1 = 1/delta (inverse); 2 = 1/delta^2 (inverse-square)
_C.DATA.WEIGHTED_SAMPLE_DISTANCE_POWER = 1
# Progress = original_frame_index / PROGRESS_MAX_FRAMES. Use 'auto' to scan train+val videos.
_C.DATA.PROGRESS_MAX_FRAMES = 'auto'
_C.DATA.SAMPLES_PER_VIDEO = 100  # random clip-pair samples drawn per video each epoch
_C.DATA.LABEL_LIST = ''

# -----------------------------------------------------------------------------
# Model settings
# -----------------------------------------------------------------------------
_C.MODEL = CN()
_C.MODEL.ARCH = 'ViT-B/32'
_C.MODEL.MLP_DROPOUT = 0.
_C.MODEL.PRETRAINED = None
_C.MODEL.RESUME = None
_C.MODEL.FIX_TEXT = True
_C.MODEL.FREEZE_CLIP = True
# TimeRewarder head (discrete bins by default)
_C.MODEL.BIN_NUM = 20
_C.MODEL.USE_BIN = True
_C.MODEL.DIFF_REPRESENTATION = False
_C.MODEL.USE_TEXT = True
# Model the reverse (time-flipped) pair with negated progress labels; set False to ablate.
_C.MODEL.IMPLICIT_NEGATIVE = True
_C.MODEL.MIT_LAYERS = 1

# -----------------------------------------------------------------------------
# Training settings
# -----------------------------------------------------------------------------
_C.TRAIN = CN()
_C.TRAIN.EPOCHS = 15
_C.TRAIN.VAL_FREQ = 2  # run validation every N epochs
_C.TRAIN.WARMUP_EPOCHS = 5
_C.TRAIN.WEIGHT_DECAY = 0.001
_C.TRAIN.LR = 8.e-6
_C.TRAIN.BATCH_SIZE = 8
_C.TRAIN.OPT_LEVEL = 'O1'
_C.TRAIN.AUTO_RESUME = True

# -----------------------------------------------------------------------------
# Augmentation settings
# -----------------------------------------------------------------------------
_C.AUG = CN()
_C.AUG.COLOR_JITTER = 0.8
_C.AUG.GRAY_SCALE = 0.2

# -----------------------------------------------------------------------------
# Testing settings
# -----------------------------------------------------------------------------
_C.TEST = CN()
_C.TEST.BATCH_SIZE = 8

# -----------------------------------------------------------------------------
# Misc
# -----------------------------------------------------------------------------
_C.OUTPUT = ''
_C.SAVE_FREQ = 20
_C.PRINT_FREQ = 10
_C.SEED = 1024



def _update_config_from_file(config, cfg_file):
    config.defrost()
    with open(cfg_file, 'r') as f:
        yaml_cfg = yaml.load(f, Loader=yaml.FullLoader)

    for cfg in yaml_cfg.setdefault('BASE', ['']):
        if cfg:
            _update_config_from_file(
                config, os.path.join(os.path.dirname(cfg_file), cfg)
            )
    print('=> merge config from {}'.format(cfg_file))
    config.merge_from_file(cfg_file)
    config.freeze()


def _strip_distributed_opts(opts):
    """Remove --local_rank tokens absorbed by argparse.REMAINDER."""
    if not opts:
        return opts
    cleaned = []
    i = 0
    while i < len(opts):
        tok = opts[i]
        if tok in ('--local_rank', '--local-rank'):
            i += 2
            continue
        if tok.startswith(('--local_rank=', '--local-rank=')):
            i += 1
            continue
        cleaned.append(tok)
        i += 1
    return cleaned


def update_config(config, args):
    _update_config_from_file(config, args.config)

    config.defrost()
    if args.opts:
        config.merge_from_list(_strip_distributed_opts(args.opts))
    # merge from specific arguments
    if args.batch_size:
        config.TRAIN.BATCH_SIZE = args.batch_size
    if args.pretrained:
        config.MODEL.PRETRAINED = args.pretrained
    if args.resume:
        config.MODEL.RESUME = args.resume
    if args.output:
        config.OUTPUT = args.output
    # set local rank for distributed training
    config.LOCAL_RANK = (
        args.local_rank if args.local_rank >= 0 else int(os.environ.get('LOCAL_RANK', 0))
    )
    config.freeze()


def get_config(args):
    """Get a yacs CfgNode object with default values."""
    # Return a clone so that the defaults will not be altered
    # This is for the "local variable" use pattern
    config = _C.clone()
    update_config(config, args)

    return config