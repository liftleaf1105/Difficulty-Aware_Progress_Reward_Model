from __future__ import annotations

from typing import Sequence
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


class CLIPViTB16Encoder(nn.Module):
    """
    Frozen CLIP ViT-B/16 wrapper for pure-vision frame & instruction encoding.
    Supports both OpenAI `clip` and `open_clip` (with QuickGELU alignment).
    Outputs L2-normalized float32 embeddings of dim 512.
    """

    def __init__(self, device: str | torch.device = "cuda", model_name: str = "ViT-B/16"):
        super().__init__()
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.model_name = model_name
        self.backend = None
        self._tokenizer = None
        self._text_cache: dict[tuple[str, ...], torch.Tensor] = {}

        try:
            import clip as openai_clip

            self.model, _ = openai_clip.load(model_name, device=self.device, jit=False)
            self._tokenizer = openai_clip.tokenize
            self.backend = "openai_clip"
        except ImportError:
            import open_clip

            oc_name = model_name.replace("/", "-")
            q_name = f"{oc_name}-quickgelu" if not oc_name.endswith("-quickgelu") else oc_name
            try:
                self.model, _, _ = open_clip.create_model_and_transforms(
                    q_name, pretrained="openai", device=self.device
                )
                self._tokenizer = open_clip.get_tokenizer(q_name)
                self.backend = f"open_clip ({q_name})"
            except Exception:
                self.model, _, _ = open_clip.create_model_and_transforms(
                    oc_name, pretrained="openai", device=self.device
                )
                self._tokenizer = open_clip.get_tokenizer(oc_name)
                self.backend = f"open_clip ({oc_name})"

        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

        self.embed_dim = int(self.model.visual.output_dim)
        self.register_buffer(
            "mean", torch.tensor(CLIP_MEAN, dtype=torch.float32, device=self.device).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "std", torch.tensor(CLIP_STD, dtype=torch.float32, device=self.device).view(1, 3, 1, 1)
        )

    def _preprocess_frames(self, frames: np.ndarray | torch.Tensor) -> torch.Tensor:
        if isinstance(frames, np.ndarray):
            x = torch.from_numpy(frames)
        else:
            x = frames

        x = x.to(self.device)
        if x.ndim == 3:
            x = x.unsqueeze(0)
        if x.shape[-1] == 3 and x.shape[1] != 3:
            x = x.permute(0, 3, 1, 2)

        x = x.float()
        if x.max() > 1.5:
            x = x / 255.0

        if x.shape[-2:] != (224, 224):
            x = F.interpolate(x, size=(224, 224), mode="bicubic", align_corners=False)
        x = x.clamp(0.0, 1.0)
        return (x - self.mean) / self.std

    @torch.no_grad()
    def encode_images(self, frames: np.ndarray | torch.Tensor, batch_size: int = 64) -> torch.Tensor:
        x = self._preprocess_frames(frames)
        feats = []
        use_amp = self.device.type == "cuda"
        for i in range(0, x.shape[0], batch_size):
            batch = x[i : i + batch_size]
            with torch.amp.autocast('cuda', enabled=use_amp):
                z = self.model.encode_image(batch)
            z = F.normalize(z.float(), dim=-1, eps=1e-6)
            feats.append(z)
        return torch.cat(feats, dim=0)

    @torch.no_grad()
    def encode_texts(self, texts: Sequence[str], use_cache: bool = True) -> torch.Tensor:
        key = tuple(texts)
        if use_cache and key in self._text_cache:
            return self._text_cache[key]

        tokens = self._tokenizer(list(texts)).to(self.device)
        use_amp = self.device.type == "cuda"
        with torch.amp.autocast('cuda', enabled=use_amp):
            e = self.model.encode_text(tokens)
        e = F.normalize(e.float(), dim=-1, eps=1e-6)
        if use_cache:
            self._text_cache[key] = e
        return e
