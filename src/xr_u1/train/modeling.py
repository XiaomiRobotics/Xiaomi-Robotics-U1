"""FSDP2 model wrappers for AR and ScanAR training.

``U1TrainModel.forward(sample)`` runs the backbone and the loss in one module call so that FSDP keeps
the root parameters (embeddings, final norm, lm_head) gathered for the chunked loss and for its
recomputation in backward.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Optional

import torch
import torch.distributed as dist
import torch.nn as nn

from ..scanar import rules
from ..tokens import IDS
from .data import Sample
from .losses import chunked_ce_sum, chunked_kl_sum

_FLEX_BUCKET = 1024  # pad ScanAR sequences to a multiple of this to limit flex-attention recompiles


def _block_mask(lay: rules.ScanARLayout, padded: int, device):
    from torch.nn.attention.flex_attention import create_block_mask

    n = lay.length
    pad = padded - n
    kind = torch.cat([lay.kind, torch.full((pad,), rules.KIND_PAD)]).to(device)
    rs = torch.cat([lay.row_start, torch.arange(n, padded)]).to(device)
    re_ = torch.cat([lay.row_end, torch.arange(n, padded)]).to(device)
    ce = torch.cat([lay.context_end, torch.zeros(pad, dtype=torch.long)]).to(device)

    def mask_mod(b, h, q, k):
        return rules.allowed(q, k, kind, rs, re_, ce)

    return create_block_mask(mask_mod, B=None, H=None, Q_LEN=padded, KV_LEN=padded, device=device)


class U1TrainModel(nn.Module):
    def __init__(self, lm: nn.Module, objective: str, image_weight: float = 1.0, text_weight: float = 1.0,
                 loss_chunk: int = 1024):
        super().__init__()
        self.lm = lm
        self.objective = objective
        self.image_weight, self.text_weight = image_weight, text_weight
        self.loss_chunk = loss_chunk

    def hidden_states(self, s: Sample) -> torch.Tensor:
        dev = self.lm.lm_head.weight.device
        ids, pos = s.input_ids, s.position_ids
        if self.objective == "scanar":
            padded = math.ceil(len(ids) / _FLEX_BUCKET) * _FLEX_BUCKET
            mask = _block_mask(s.layout, padded, dev)
            n = len(ids)
            ids = torch.cat([ids, torch.full((padded - n,), IDS.pad)])
            pos = torch.cat([pos, torch.zeros(padded - n, dtype=torch.long)])
            out = self.lm.model(input_ids=ids[None].to(dev), position_ids=pos[None].to(dev), attention_mask=mask,
                                use_cache=False)
            return out.last_hidden_state[0, :n]
        out = self.lm.model(input_ids=ids[None].to(dev), position_ids=pos[None].to(dev), use_cache=False)
        return out.last_hidden_state[0]

    def forward(self, s: Sample, teacher_logits: Optional[torch.Tensor] = None, distill_weight: float = 0.0,
                distill_temperature: float = 2.0) -> dict[str, torch.Tensor]:
        hidden = self.hidden_states(s)
        dev = hidden.device
        labels = s.labels.to(dev)
        n = s.real_len
        tgt = torch.nonzero(labels[:n].ne(-100) & s.source[:n].to(dev).ge(0)).flatten()
        vis = s.is_visual[:n].to(dev)[tgt]
        src = s.source.to(dev)[tgt]
        w = self.lm.lm_head.weight
        out = {}
        total = hidden.new_zeros((), dtype=torch.float32)
        for name, sel, weight in (("image_ce", vis, self.image_weight), ("text_ce", ~vis, self.text_weight)):
            cnt = int(sel.sum())
            if cnt:
                ce = chunked_ce_sum(hidden[src[sel]], w, labels[tgt[sel]], self.loss_chunk) / cnt
                total = total + weight * ce
                out[name] = ce.detach()
            out[name.replace("_ce", "_tokens")] = torch.tensor(cnt, device=dev)
        if teacher_logits is not None and distill_weight > 0:
            kl = chunked_kl_sum(hidden[src[vis]], w, teacher_logits, distill_temperature) / max(int(vis.sum()), 1)
            total = total + distill_weight * kl
            out["distill_kl"] = kl.detach()
        out["loss"] = total
        return out


class TeacherModel(nn.Module):
    """Frozen plain-AR teacher: logits for the visual targets of a sample (read at position - 1)."""

    def __init__(self, lm: nn.Module):
        super().__init__()
        self.lm = lm.requires_grad_(False)

    @torch.no_grad()
    def forward(self, s: Sample) -> torch.Tensor:
        dev = self.lm.lm_head.weight.device
        n = s.real_len
        ids = s.input_ids[:n]
        h = self.lm.model(input_ids=ids[None].to(dev), position_ids=torch.arange(n, device=dev)[None],
                          use_cache=False).last_hidden_state[0]
        labels = s.labels[:n]
        tgt = torch.nonzero(labels.ne(-100) & s.source[:n].ge(0) & s.is_visual[:n]).flatten().to(dev)
        return h[tgt - 1] @ self.lm.lm_head.weight.T  # bf16 [N_visual, V]


# --------------------------------------------------------------------------- building / sharding
def build_lm(path: str, attn_implementation: str, dtype=torch.float32, gradient_checkpointing: bool = True):
    """Instantiate Qwen3ForCausalLM from ``path``'s config on the meta device (weights loaded after sharding)."""
    from transformers import AutoConfig, AutoModelForCausalLM

    cfg = AutoConfig.from_pretrained(path)
    cfg.attention_dropout = 0.0
    with torch.device("meta"):
        lm = AutoModelForCausalLM.from_config(cfg, torch_dtype=dtype, attn_implementation=attn_implementation)
    if gradient_checkpointing:
        lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    lm.config.use_cache = False
    return lm


def shard(module: nn.Module, lm: nn.Module, mesh=None, param_dtype=torch.bfloat16, reduce_dtype=torch.float32,
          reshard_after_forward: bool = True):
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

    mp = MixedPrecisionPolicy(param_dtype=param_dtype, reduce_dtype=reduce_dtype)
    for layer in lm.model.layers:
        fully_shard(layer, mesh=mesh, mp_policy=mp, reshard_after_forward=reshard_after_forward)
    fully_shard(module, mesh=mesh, mp_policy=mp, reshard_after_forward=reshard_after_forward)
    return module


@torch.no_grad()
def load_hf_weights(module: nn.Module, prefix: str, path: str, device: torch.device) -> None:
    """Stream safetensors shards into an FSDP2-sharded module: rank 0 reads, everyone takes its shard."""
    from safetensors import safe_open
    from torch.distributed.tensor import DTensor, distribute_tensor

    rank = dist.get_rank()
    index_file = Path(path) / "model.safetensors.index.json"
    if index_file.exists():
        index = json.loads(index_file.read_text())["weight_map"]
    else:  # single-file checkpoint
        with safe_open(str(Path(path) / "model.safetensors"), framework="pt", device="cpu") as f:
            index = {k: "model.safetensors" for k in f.keys()}
    handles: dict[str, object] = {}
    params = dict(module.named_parameters())
    params.update(dict(module.named_buffers()))
    for name, param in params.items():
        if not name.startswith(prefix):
            continue
        key = name[len(prefix):]
        if key not in index:
            if "rotary_emb" in key:
                continue
            raise KeyError(f"{key} missing from checkpoint {path}")
        full = torch.empty(param.shape, dtype=param.dtype, device=device)
        if rank == 0:
            f = index[key]
            if f not in handles:
                handles[f] = safe_open(str(Path(path) / f), framework="pt", device="cpu")
            full.copy_(handles[f].get_tensor(key))
        dist.broadcast(full, src=0)
        if isinstance(param, DTensor):
            param.copy_(distribute_tensor(full, param.device_mesh, param.placements))
        else:
            param.copy_(full)


def init_rotary(lm: nn.Module, device) -> None:
    """Rotary inv_freq buffers are not in the checkpoint; recompute them after ``to_empty``."""
    rot = lm.model.rotary_emb
    inv, scaling = rot.rope_init_fn(rot.config, device)
    rot.inv_freq = inv
    rot.original_inv_freq = inv
    rot.attention_scaling = scaling
