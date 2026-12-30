import re
import torch
import torch.nn as nn
import torchvision.models as models
from torchvision.transforms import Normalize

import models.clip_withhead as clip_withhead
from models import repo_paths


def _ckpt_is_text(ckpt):
    return "_text" in (ckpt or "").lower()


def _timerewarder_hparams_from_ckpt_path(ckpt, bin_num, diff_representation):
    """Optional filename hints (*_Nbins*, *_diffrep*)."""
    bn = bin_num
    diff = diff_representation
    if ckpt:
        low = ckpt.lower()
        if "bins" in low:
            m = re.search(r"_(\d+)bins", low)
            if m:
                bn = int(m.group(1))
        if "diffrep" in low:
            diff = True
    return bn, diff


def resolve_timerewarder_use_text(ckpt, timerewarder_use_text, parse_ckpt_hints):
    """A checkpoint is text-conditioned only if its name carries the _text tag."""
    if parse_ckpt_hints:
        return _ckpt_is_text(ckpt)
    return bool(timerewarder_use_text)


def get_cost_encoder(
    name,
    device,
    ckpt=None,
    task_name=None,
    *,
    timerewarder_use_text=False,
    timerewarder_bin_num=20,
    timerewarder_diff_representation=False,
    timerewarder_mit_layers=1,
    timerewarder_parse_ckpt_hints=False,
    timerewarder_t_override=0,
):
    if name == 'timerewarder' and ckpt is None:
        raise ValueError("cost_encoder='timerewarder' requires cost_encoder_ckpt to be set")
    if name == 'resnet':
        encoder = ResNet(base_encoder=models.__dict__['resnet50']).to(device)
        encoder.eval()
    elif name == 'timerewarder':
        bin_num = int(timerewarder_bin_num)
        diff_representation = bool(timerewarder_diff_representation)
        if timerewarder_parse_ckpt_hints:
            bin_num, diff_representation = _timerewarder_hparams_from_ckpt_path(
                ckpt, bin_num, diff_representation)

        use_text = resolve_timerewarder_use_text(
            ckpt, timerewarder_use_text, timerewarder_parse_ckpt_hints)
        T = 1 if not use_text else 3
        if int(timerewarder_t_override or 0) > 0:
            T = int(timerewarder_t_override)

        encoder = clip_withhead.load(
            model_path=ckpt,
            T=T,
            mit_layers=int(timerewarder_mit_layers),
            bin_num=bin_num,
            diff_representation=diff_representation,
            use_text=use_text,
        )[0]
        encoder = encoder.to(device)
        encoder.eval()
    elif name == 'gt':
        encoder = None
    else:
        raise NotImplementedError
    return encoder


class ResNet(nn.Module):
    def __init__(self, base_encoder=models.__dict__['resnet50']):
        super(ResNet, self).__init__()
        self.encoder = base_encoder(num_classes=1000, pretrained=True)
        self.img_norm = Normalize(mean=torch.tensor([0.485, 0.456, 0.406]),
                                    std=torch.tensor([0.229, 0.224, 0.225]))

    def forward(self, obs, spacial=True, normalize=True):
        obs = obs[:,-3:]/255.0
        if normalize:
            obs = self.img_norm(obs)
        if not spacial:
            h = self.encoder(obs)
            h = h.view(obs.shape[0], -1)
            return h
        else:
            h = obs
        i = 0
        for m in list(self.encoder.children()):
            i += 1
            if i <= 8:
                h = m(h)
        h = h.view(obs.shape[0], -1)
        return h
