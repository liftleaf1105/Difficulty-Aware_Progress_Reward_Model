import os
import sys
from pathlib import Path

_TRAINING_ROOT = Path(__file__).resolve().parent
_REPO_ROOT = _TRAINING_ROOT.parent
# Repo root first so `models` resolves to the shared models/ package (the unified
# CLIPwithHead used by both training and RL inference). Training-only packages
# (utils, datasets) have no name clash and resolve from _TRAINING_ROOT.
for _p in (str(_TRAINING_ROOT), str(_REPO_ROOT)):
    if _p in sys.path:
        sys.path.remove(_p)
sys.path.insert(0, str(_TRAINING_ROOT))
sys.path.insert(0, str(_REPO_ROOT))

import torch
import torch.backends.cudnn as cudnn
import torch.distributed as dist
import argparse
import datetime
import time
import numpy as np
import random

from models import clip_withhead as xclip
from utils.config import get_config
from utils.optimizer import build_optimizer, build_scheduler
from utils.tools import (
    AverageMeter, epoch_saving, load_checkpoint, generate_text, auto_resume_helper,
)
from datasets.build import build_dataloader
from utils.logger import create_logger
from torch.amp import autocast, GradScaler


def parse_option():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', '-cfg', required=True, type=str, default='configs/metaworld.yaml')
    parser.add_argument('--opts', default=None, nargs=argparse.REMAINDER)
    parser.add_argument('--output', type=str, default='exp')
    parser.add_argument('--resume', type=str)
    parser.add_argument('--pretrained', type=str)
    parser.add_argument('--batch-size', type=int)
    parser.add_argument('--local_rank', type=int, default=-1)
    args = parser.parse_args()
    return args, get_config(args)


def _maybe_text_labels(config, train_data, val_data):
    if not config.MODEL.USE_TEXT:
        return None
    if train_data is not None:
        return generate_text(train_data)
    return generate_text(val_data)


def main(config):
    train_data, val_data, train_loader, val_loader = build_dataloader(logger, config)
    t_model = config.DATA.NUM_FRAMES_CLIP if config.DATA.USE_ORDER else config.DATA.NUM_FRAMES
    text_labels = _maybe_text_labels(config, train_data, val_data)

    model, _ = xclip.load(
        config.MODEL.PRETRAINED, config.MODEL.ARCH,
        device='cpu', jit=False, T=t_model,
        mlp_droprate=config.MODEL.MLP_DROPOUT,
        use_cache=config.MODEL.FIX_TEXT,
        mit_layers=config.MODEL.MIT_LAYERS,
        bin_num=config.MODEL.BIN_NUM,
        use_bin=config.MODEL.USE_BIN,
        diff_representation=config.MODEL.DIFF_REPRESENTATION,
        use_text=config.MODEL.USE_TEXT,
        implicit_negative=config.MODEL.IMPLICIT_NEGATIVE,
        logger=logger,
    )
    model = model.cuda()

    optimizer = build_optimizer(config, model)
    lr_scheduler = build_scheduler(config, optimizer, len(train_loader))
    use_amp = config.TRAIN.OPT_LEVEL != 'O0'
    scaler = GradScaler('cuda', enabled=use_amp)
    model = torch.nn.parallel.DistributedDataParallel(
        model, device_ids=[config.LOCAL_RANK], broadcast_buffers=False, find_unused_parameters=True)

    start_epoch, max_accuracy = 0, 0.0
    if config.TRAIN.AUTO_RESUME:
        resume_file = auto_resume_helper(config.OUTPUT)
        if resume_file:
            config.defrost()
            config.MODEL.RESUME = resume_file
            config.freeze()
            logger.info(f'auto resuming from {resume_file}')
    if config.MODEL.RESUME:
        start_epoch, max_accuracy = load_checkpoint(config, model.module, optimizer, lr_scheduler, logger)

    for epoch in range(start_epoch, config.TRAIN.EPOCHS):
        train_loader.sampler.set_epoch(epoch)
        train_one_epoch(epoch, model, optimizer, lr_scheduler, train_loader, text_labels, config, scaler)
        if epoch % config.TRAIN.VAL_FREQ == 0 or epoch == (config.TRAIN.EPOCHS - 1):
            test_loss, reg_loss, _ = validate_progresspredict(
                val_loader, text_labels, model, config)
            logger.info(f"Test loss on {len(val_data)} val videos: {test_loss:.4f}")
        if dist.get_rank() == 0 and (epoch % config.SAVE_FREQ == 0 or epoch == config.TRAIN.EPOCHS - 1) and epoch > 0:
            epoch_saving(config, epoch, model.module, max_accuracy, optimizer, lr_scheduler, logger, config.OUTPUT, True)

    dist.barrier()


@torch.no_grad()
def validate_progresspredict(val_loader, text_labels, model, config):
    model.eval()
    net = model.module
    test_loss_meter = AverageMeter()
    regression_loss_meter = AverageMeter()
    texts = None
    if text_labels is not None:
        texts = text_labels.cuda(non_blocking=True)
        if texts.shape[0] == 1:
            texts = texts.view(1, -1)
    for batch_data in val_loader:
        images = batch_data['imgs'].cuda(non_blocking=True).float()
        progress = batch_data.get('progress')
        progress = progress.cuda(non_blocking=True).float() if progress is not None else None
        with autocast('cuda', enabled=(config.TRAIN.OPT_LEVEL != 'O0')):
            total_loss, regression_loss, _ = net(
                images, texts,
                num_clips=config.DATA.NUM_CLIPS, progress=progress, show_bin=False)
        n = images.shape[0]
        test_loss_meter.update(total_loss.item(), n)
        regression_loss_meter.update(regression_loss.item(), n)
    if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
        for meter in (test_loss_meter, regression_loss_meter):
            stats = torch.tensor([meter.sum, meter.count], dtype=torch.float64, device='cuda')
            dist.all_reduce(stats)
            meter.sum, meter.count = stats[0].item(), stats[1].item()
            meter.avg = meter.sum / max(meter.count, 1)
    return (test_loss_meter.avg, regression_loss_meter.avg, {})


def train_one_epoch(epoch, model, optimizer, lr_scheduler, train_loader, text_labels, config, scaler):
    model.train()
    num_steps = len(train_loader)
    tot_loss_meter = AverageMeter()
    reg_loss_meter = AverageMeter()
    batch_time = AverageMeter()
    start = time.time()
    end = time.time()

    texts = None
    if text_labels is not None:
        texts = text_labels.cuda(non_blocking=True)
        if texts.shape[0] == 1:
            texts = texts.view(1, -1)

    for idx, batch_data in enumerate(train_loader):
        images = batch_data['imgs'].cuda(non_blocking=True)
        progress = batch_data.get('progress')
        progress = progress.cuda(non_blocking=True) if progress is not None else None

        with autocast('cuda', enabled=(config.TRAIN.OPT_LEVEL != 'O0')):
            total_loss, regression_loss, _ = model(
                images, texts,
                num_clips=config.DATA.NUM_CLIPS, progress=progress)

        optimizer.zero_grad()
        scaler.scale(total_loss).backward()
        scaler.step(optimizer)
        scaler.update()
        lr_scheduler.step_update(epoch * num_steps + idx)

        n = images.shape[0]
        tot_loss_meter.update(total_loss.item(), n)
        reg_loss_meter.update(regression_loss.item(), n)
        batch_time.update(time.time() - end)
        end = time.time()

        if idx % config.PRINT_FREQ == 0:
            lr = optimizer.param_groups[0]['lr']
            mem = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
            eta = batch_time.avg * (num_steps - idx)
            logger.info(
                f'Train: [{epoch}/{config.TRAIN.EPOCHS}][{idx}/{num_steps}] '
                f'eta {datetime.timedelta(seconds=int(eta))} lr {lr:.9f} '
                f'tot_loss {tot_loss_meter.val:.4f} ({tot_loss_meter.avg:.4f}) '
                f'regression_loss {reg_loss_meter.val:.4f} ({reg_loss_meter.avg:.4f}) '
                f'mem {mem:.0f}MB')

    logger.info(f"EPOCH {epoch} training takes {datetime.timedelta(seconds=int(time.time() - start))}")


if __name__ == '__main__':
    args, config = parse_option()
    if 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
        rank = int(os.environ['RANK'])
        world_size = int(os.environ['WORLD_SIZE'])
    else:
        rank = -1
        world_size = -1
    local_rank = args.local_rank if args.local_rank >= 0 else int(os.environ.get('LOCAL_RANK', 0))
    torch.cuda.set_device(local_rank)
    torch.distributed.init_process_group(backend='nccl', init_method='env://', world_size=world_size, rank=rank)
    torch.distributed.barrier(device_ids=[local_rank])

    seed = config.SEED + dist.get_rank()
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    cudnn.benchmark = True

    Path(config.OUTPUT).mkdir(parents=True, exist_ok=True)
    logger = create_logger(output_dir=config.OUTPUT, dist_rank=dist.get_rank(), name=config.MODEL.ARCH)
    logger.info(f'working dir: {config.OUTPUT}')

    main(config)
