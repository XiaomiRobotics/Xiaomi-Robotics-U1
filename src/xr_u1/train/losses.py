"""Memory-friendly losses over the 282,926-token vocabulary.

Logits are never materialized for the whole sequence: hidden states are processed in chunks, and
each chunk's logits are recomputed in backward (activation checkpointing), so peak memory is one
chunk of logits.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def _ce_chunk(h: torch.Tensor, w: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy((h @ w.T).float(), y, reduction="sum")


def chunked_ce_sum(hidden: torch.Tensor, weight: torch.Tensor, targets: torch.Tensor, chunk: int = 1024) -> torch.Tensor:
    """Sum of cross-entropy of ``targets`` [N] from ``hidden`` [N, D] with output matrix ``weight`` [V, D]."""
    total = hidden.new_zeros((), dtype=torch.float32)
    for i in range(0, hidden.shape[0], chunk):
        total = total + checkpoint(_ce_chunk, hidden[i : i + chunk], weight, targets[i : i + chunk], use_reentrant=False)
    return total


def _kl_chunk(h: torch.Tensor, w: torch.Tensor, teacher_logits: torch.Tensor, temperature: float) -> torch.Tensor:
    s = (h @ w.T).float() / temperature
    t = teacher_logits.float() / temperature
    return F.kl_div(s.log_softmax(-1), t.log_softmax(-1), log_target=True, reduction="sum") * temperature**2


def chunked_kl_sum(hidden: torch.Tensor, weight: torch.Tensor, teacher_logits: torch.Tensor, temperature: float = 2.0,
                   chunk: int = 256) -> torch.Tensor:
    """Sum over positions of T^2 * KL(teacher || student) on the full vocabulary."""
    total = hidden.new_zeros((), dtype=torch.float32)
    for i in range(0, hidden.shape[0], chunk):
        total = total + checkpoint(_kl_chunk, hidden[i : i + chunk], weight, teacher_logits[i : i + chunk], temperature,
                                   use_reentrant=False)
    return total
