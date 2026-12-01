"""Sampling settings and vectorized token sampling."""
from __future__ import annotations

from dataclasses import dataclass, fields, replace
from typing import Any, Optional

import torch


@dataclass
class SamplingConfig:
    """Separate settings for visual tokens and for text / structure tokens.

    ``guidance_scale`` is classifier-free guidance on visual tokens: ``u + s * (c - u)``. Set it to 1.0
    to disable the unconditional branch.
    """

    guidance_scale: float = 3.0
    visual_temperature: float = 1.0
    visual_top_k: int = 5120
    visual_top_p: float = 1.0
    text_temperature: float = 0.7
    text_top_k: int = 200
    text_top_p: float = 0.5
    max_new_tokens: int = 32768
    max_images: Optional[int] = None  # stop after this many output images
    header: str = "greedy"  # "greedy" | "sample": how the "H*W" image header is decoded when not forced
    seed: Optional[int] = None

    @classmethod
    def from_dict(cls, d: dict[str, Any], **overrides) -> "SamplingConfig":
        names = {f.name for f in fields(cls)}
        merged = {k: v for k, v in {**d, **overrides}.items() if k in names and v is not None}
        return cls(**merged)

    def update(self, **kw) -> "SamplingConfig":
        return replace(self, **{k: v for k, v in kw.items() if v is not None})


def cfg(cond: torch.Tensor, uncond: Optional[torch.Tensor], scale: float) -> torch.Tensor:
    """Classifier-free guidance on logits (equal to guidance on log-probs: the per-row constant cancels)."""
    if uncond is None or scale == 1.0:
        return cond
    return uncond + scale * (cond - uncond)


def sample(logits: torch.Tensor, temperature: float, top_k: int, top_p: float,
           generator: Optional[torch.Generator] = None) -> torch.Tensor:
    """logits [..., V] -> ids [...]. ``temperature <= 0`` is greedy."""
    shape = logits.shape[:-1]
    logits = logits.reshape(-1, logits.shape[-1]).float()
    if temperature <= 0:
        return logits.argmax(-1).view(shape)
    logits = logits / temperature
    if 0 < top_k < logits.shape[-1]:
        vals, idx = logits.topk(top_k, dim=-1)  # sorted descending
    else:
        vals, idx = logits.sort(dim=-1, descending=True)
    if top_p < 1.0:
        probs = vals.softmax(-1)
        drop = probs.cumsum(-1) - probs > top_p  # keep the smallest prefix with mass >= top_p
        vals = vals.masked_fill(drop, float("-inf"))
    choice = torch.multinomial(vals.softmax(-1), 1, generator=generator)
    return idx.gather(-1, choice).view(shape)
