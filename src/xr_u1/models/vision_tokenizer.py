# Copyright 2025 BAAI and Xiaomi Robotics. SPDX-License-Identifier: Apache-2.0
"""IBQ vision tokenizer (Emu3.5): 16x16 pixel patches <-> codes in [0, 131072).

Inference-only port of the Emu3.5 IBQ model. Parameter names match the original checkpoint, so
both ``model.ckpt`` (Lightning ``state_dict``) and ``model.safetensors`` load directly.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image


@dataclass
class IBQConfig:
    ch: int = 256
    ch_mult: tuple[int, ...] = (1, 1, 2, 2, 4)
    num_res_blocks: int = 4
    attn_resolutions: tuple[int, ...] = (16,)
    resolution: int = 256
    in_channels: int = 3
    out_ch: int = 3
    z_channels: int = 256
    n_embed: int = 131072
    embed_dim: int = 256

    @property
    def downsample(self) -> int:
        return 2 ** (len(self.ch_mult) - 1)


def _swish(x: torch.Tensor) -> torch.Tensor:
    # Written as x * sigmoid(x) (not F.silu) to reproduce the reference codes bit-exactly.
    return x * torch.sigmoid(x)


def _norm(c: int) -> nn.GroupNorm:
    return nn.GroupNorm(32, c, eps=1e-6, affine=True)


class ResnetBlock(nn.Module):
    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.norm1, self.conv1 = _norm(cin), nn.Conv2d(cin, cout, 3, 1, 1)
        self.norm2, self.conv2 = _norm(cout), nn.Conv2d(cout, cout, 3, 1, 1)
        if cin != cout:
            self.nin_shortcut = nn.Conv2d(cin, cout, 1)

    def forward(self, x):
        h = self.conv1(_swish(self.norm1(x)))
        h = self.conv2(_swish(self.norm2(h)))
        if hasattr(self, "nin_shortcut"):
            x = self.nin_shortcut(x)
        return x + h


class AttnBlock(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        self.norm = _norm(c)
        self.q, self.k, self.v, self.proj_out = (nn.Conv2d(c, c, 1) for _ in range(4))

    def forward(self, x):
        b, c, h, w = x.shape
        y = self.norm(x)
        q, k, v = (m(y).reshape(b, 1, c, h * w).transpose(-1, -2) for m in (self.q, self.k, self.v))
        out = F.scaled_dot_product_attention(q, k, v).transpose(-1, -2).reshape(b, c, h, w)
        return x + self.proj_out(out)


class _Level(nn.Module):
    def __init__(self):
        super().__init__()
        self.block, self.attn = nn.ModuleList(), nn.ModuleList()


class _Mid(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        self.block_1, self.attn_1, self.block_2 = ResnetBlock(c, c), AttnBlock(c), ResnetBlock(c, c)

    def forward(self, x):
        return self.block_2(self.attn_1(self.block_1(x)))


class _Down(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        self.conv = nn.Conv2d(c, c, 3, 2, 0)

    def forward(self, x):
        return self.conv(F.pad(x, (0, 1, 0, 1)))


class _Up(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        self.conv = nn.Conv2d(c, c, 3, 1, 1)

    def forward(self, x):
        return self.conv(F.interpolate(x, scale_factor=2.0, mode="nearest"))


class Encoder(nn.Module):
    def __init__(self, cfg: IBQConfig):
        super().__init__()
        self.conv_in = nn.Conv2d(cfg.in_channels, cfg.ch, 3, 1, 1)
        res, cin = cfg.resolution, cfg.ch
        in_mult = (1,) + tuple(cfg.ch_mult)
        self.down = nn.ModuleList()
        for i, mult in enumerate(cfg.ch_mult):
            level, cin, cout = _Level(), cfg.ch * in_mult[i], cfg.ch * mult
            for _ in range(cfg.num_res_blocks):
                level.block.append(ResnetBlock(cin, cout))
                cin = cout
                if res in cfg.attn_resolutions:
                    level.attn.append(AttnBlock(cin))
            if i != len(cfg.ch_mult) - 1:
                level.downsample = _Down(cin)
                res //= 2
            self.down.append(level)
        self.mid = _Mid(cin)
        self.norm_out, self.conv_out = _norm(cin), nn.Conv2d(cin, cfg.z_channels, 3, 1, 1)

    def forward(self, x):
        h = self.conv_in(x)
        for level in self.down:
            for j, blk in enumerate(level.block):
                h = blk(h)
                if len(level.attn):
                    h = level.attn[j](h)
            if hasattr(level, "downsample"):
                h = level.downsample(h)
        return self.conv_out(_swish(self.norm_out(self.mid(h))))


class Decoder(nn.Module):
    def __init__(self, cfg: IBQConfig):
        super().__init__()
        n = len(cfg.ch_mult)
        cin = cfg.ch * cfg.ch_mult[-1]
        res = cfg.resolution // 2 ** (n - 1)
        self.conv_in = nn.Conv2d(cfg.z_channels, cin, 3, 1, 1)
        self.mid = _Mid(cin)
        self.up = nn.ModuleList()
        for i in reversed(range(n)):
            level, cout = _Level(), cfg.ch * cfg.ch_mult[i]
            for _ in range(cfg.num_res_blocks + 1):
                level.block.append(ResnetBlock(cin, cout))
                cin = cout
                if res in cfg.attn_resolutions:
                    level.attn.append(AttnBlock(cin))
            if i != 0:
                level.upsample = _Up(cin)
                res *= 2
            self.up.insert(0, level)
        self.norm_out, self.conv_out = _norm(cin), nn.Conv2d(cin, cfg.out_ch, 3, 1, 1)

    def forward(self, z):
        h = self.mid(self.conv_in(z))
        for level in reversed(self.up):
            for j, blk in enumerate(level.block):
                h = blk(h)
                if len(level.attn):
                    h = level.attn[j](h)
            if hasattr(level, "upsample"):
                h = level.upsample(h)
        return self.conv_out(_swish(self.norm_out(h)))


class _Quantize(nn.Module):
    def __init__(self, n_embed: int, embed_dim: int):
        super().__init__()
        self.embedding = nn.Embedding(n_embed, embed_dim)


class IBQ(nn.Module):
    """``encode(images) -> codes [B, H/16, W/16]`` and ``decode(codes) -> images in [-1, 1]``."""

    def __init__(self, cfg: IBQConfig | None = None):
        super().__init__()
        self.config = cfg = cfg or IBQConfig()
        self.encoder, self.decoder = Encoder(cfg), Decoder(cfg)
        self.quantize = _Quantize(cfg.n_embed, cfg.embed_dim)
        self.quant_conv = nn.Conv2d(cfg.z_channels, cfg.embed_dim, 1)
        self.post_quant_conv = nn.Conv2d(cfg.embed_dim, cfg.z_channels, 1)

    @property
    def device(self) -> torch.device:
        return self.quant_conv.weight.device

    @property
    def dtype(self) -> torch.dtype:
        return self.quant_conv.weight.dtype

    @torch.no_grad()
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, 3, H, W] in [-1, 1], H and W multiples of 16."""
        z = self.quant_conv(self.encoder(x.to(self.device, self.dtype)))  # [B, D, h, w]
        # Index propagation quantization: argmax over softmax(similarity). The softmax is kept (rather
        # than argmax of raw logits) so near-ties resolve exactly as in the reference implementation.
        logits = torch.einsum("bdhw,nd->bnhw", z, self.quantize.embedding.weight)
        return logits.softmax(dim=1).argmax(dim=1)

    @torch.no_grad()
    def decode(self, codes: torch.Tensor) -> torch.Tensor:
        """codes: [B, h, w] (or [h, w]) in [0, n_embed)."""
        if codes.dim() == 2:
            codes = codes[None]
        z = self.quantize.embedding(codes.to(self.device)).permute(0, 3, 1, 2)
        return self.decoder(self.post_quant_conv(z))

    # --------------------------------------------------------------- PIL I/O
    def encode_image(self, image: Image.Image) -> torch.Tensor:
        """PIL image whose sides are multiples of 16 -> codes [h, w] (cpu, long)."""
        w, h = image.size
        f = self.config.downsample
        if w % f or h % f:
            raise ValueError(f"image size {w}x{h} must be a multiple of {f}; resize it first")
        x = torch.from_numpy(np.asarray(image.convert("RGB"), dtype=np.float32) / 127.5 - 1.0).permute(2, 0, 1)
        return self.encode(x[None])[0].cpu()

    def decode_image(self, codes: torch.Tensor) -> Image.Image:
        x = self.decode(codes)[0].float().clamp(-1, 1)
        arr = ((x.permute(1, 2, 0).cpu().numpy() + 1.0) * 127.5).round().astype(np.uint8)
        return Image.fromarray(arr)

    # ------------------------------------------------------------ checkpoint
    @classmethod
    def from_pretrained(cls, path: str, device: str | torch.device = "cpu", dtype: torch.dtype = torch.float32) -> "IBQ":
        """Load from a local directory or a Hugging Face repo id such as ``BAAI/Emu3.5-VisionTokenizer``."""
        if not os.path.isdir(path):
            from huggingface_hub import snapshot_download

            path = snapshot_download(path, allow_patterns=["config.json", "model.safetensors"])
        cfg_file = os.path.join(path, "config.json")
        cfg = IBQConfig()
        if os.path.exists(cfg_file):
            raw = json.load(open(cfg_file))
            if "codebook_size" in raw:  # Emu3.5 Hugging Face config
                raw.setdefault("n_embed", raw["codebook_size"])
            fields = IBQConfig.__dataclass_fields__
            cfg = IBQConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in raw.items() if k in fields})
        model = cls(cfg)
        st = os.path.join(path, "model.safetensors")
        if os.path.exists(st):
            from safetensors.torch import load_file

            state = load_file(st)
        else:
            state = torch.load(os.path.join(path, "model.ckpt"), map_location="cpu", weights_only=False)
            state = state.get("state_dict", state)
        state = {k: v for k, v in state.items() if k.split(".")[0] in ("encoder", "decoder", "quantize", "quant_conv", "post_quant_conv")}
        model.load_state_dict(state, strict=True)
        return model.eval().to(device=device, dtype=dtype)

    def save_pretrained(self, path: str) -> None:
        from safetensors.torch import save_file

        os.makedirs(path, exist_ok=True)
        save_file({k: v.contiguous() for k, v in self.state_dict().items()}, os.path.join(path, "model.safetensors"))
        json.dump(asdict(self.config), open(os.path.join(path, "config.json"), "w"), indent=2)
