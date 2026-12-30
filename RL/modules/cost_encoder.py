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
    prm_rewarder_module="rl_rewarder",
    prm_gphi_ckpt=None,
    prm_ftheta_ckpt=None,
    prm_ema_alpha=0.7,
    prm_fwd_frames=1,
    prm_bwd_frames=2,
    prm_gamma_rl=0.9,
    prm_gamma_pbrs=-1.0,
    prm_reward_scale=1.0,
    prm_uniform_weights=False,
    prm_stage_sparse=False,
    prm_fwd_done_frames=-1,
    prm_allow_done_regression=False,
    prm_p_ema_alpha=1.0,
    suc_signal_scale=10.0,
    suc_scale_calib_episodes=100,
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
    elif name == 'difficulty_prm':
        import sys
        from pathlib import Path
        repo_root = str(Path(__file__).resolve().parents[2])
        if repo_root not in sys.path:
            sys.path.insert(0, repo_root)
        if prm_rewarder_module == "rl_rewarder":
            from prm.rl_rewarder import DifficultyPRMRewarder
        elif prm_rewarder_module == "rl_rewarder_v2":
            from prm.rl_rewarder_v2 import DifficultyPRMRewarder
        else:
            raise ValueError(
                f"Unsupported prm_rewarder_module={prm_rewarder_module!r}; "
                "expected 'rl_rewarder' or 'rl_rewarder_v2'."
            )
        if not prm_gphi_ckpt or not prm_ftheta_ckpt:
            raise ValueError("cost_encoder='difficulty_prm' requires prm_gphi_ckpt and prm_ftheta_ckpt")
        rewarder_kwargs = dict(
            gphi_ckpt=prm_gphi_ckpt,
            ftheta_ckpt=prm_ftheta_ckpt,
            device=device,
            ema_alpha=prm_ema_alpha,
            fwd_frames=prm_fwd_frames,
            bwd_frames=prm_bwd_frames,
            gamma_rl=prm_gamma_rl,
            gamma_pbrs=prm_gamma_pbrs,
            reward_scale=prm_reward_scale,
            uniform_weights=prm_uniform_weights,
            suc_signal_scale=suc_signal_scale,
            suc_scale_calib_episodes=suc_scale_calib_episodes,
            fwd_done_frames=None if (prm_fwd_done_frames is None or int(prm_fwd_done_frames) <= 0) else int(prm_fwd_done_frames),
            allow_done_regression=bool(prm_allow_done_regression),
            p_ema_alpha=float(prm_p_ema_alpha),
        )
        if prm_rewarder_module == "rl_rewarder":
            rewarder_kwargs["stage_sparse"] = bool(prm_stage_sparse)
        else:
            rewarder_kwargs["task_name"] = task_name
            if bool(prm_stage_sparse):
                raise ValueError("prm_stage_sparse=True is not supported by prm.rl_rewarder_v2")
        encoder = DifficultyPRMRewarder(**rewarder_kwargs)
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
