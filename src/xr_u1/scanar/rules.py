"""ScanAR decoding rule, shared by training and inference.

ScanAR generates an H x W image in W + H - 1 steps instead of H * W:

* row 0 is generated token by token (plain causal AR);
* every later row is generated in one step: the token at (r, c) is predicted from the hidden state of
  the token directly above it, (r - 1, c);
* rows r >= 1 are encoded with full visibility inside the row (and causal visibility of everything
  before the row). Row 0 is causal while it is being generated, so after it is complete it is
  re-encoded once with full in-row visibility ("commit"); those hidden states predict row 1.

Training appends a copy of row 0 (same token ids, same RoPE positions) after the sequence for every
image; the copy is the commit pass. Attention for a token at index q and a key at index k:

    text / control / row-0 visual   causal over real tokens
    visual row r >= 1               k < row_start(q)  or  k in [row_start(q), row_end(q)]
    commit copy of image i          real k < first visual of image i, or k in the same commit copy
    real tokens never see commit copies

Target of each position (which hidden state predicts it):

    text / control tokens           position - 1
    visual (0, 0)                   the <|image token|> before the payload (position - 1)
    visual (0, c)                   visual (0, c - 1)
    visual (1, c)                   commit copy, column c
    visual (r, c), r >= 2           visual (r - 1, c)
    <|extra_200|> after row r / <|image end|>   position - 1 (last visual token of the row)
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

KIND_PAD, KIND_NORMAL, KIND_VISUAL, KIND_COMMIT = -1, 0, 1, 2


@dataclass
class ImageSpan:
    """An image block inside a token sequence."""

    boi: int  # index of <|image start|>
    img: int  # index of <|image token|>
    eoi: int  # index of <|image end|>
    height: int
    width: int

    def visual_positions(self) -> torch.Tensor:
        """Indices of the H*W visual tokens (rows separated by one EOL each), row-major [H, W]."""
        start = self.img + 1
        rows = torch.arange(self.height).view(-1, 1) * (self.width + 1)
        return start + rows + torch.arange(self.width).view(1, -1)


def find_images(ids: torch.Tensor, boi_id: int, img_id: int, eoi_id: int, eol_id: int, visual_offset: int,
                decode_header=None) -> list[ImageSpan]:
    """Locate complete image blocks in a 1-D id tensor.

    H and W are inferred from the payload layout (rows end at EOL tokens), so the header text does not
    need to be decoded; ``decode_header`` is accepted for API symmetry but unused.
    """
    ids_list = ids.tolist()
    spans, i, n = [], 0, len(ids_list)
    while i < n:
        if ids_list[i] != boi_id:
            i += 1
            continue
        try:
            img = ids_list.index(img_id, i + 1)
            eoi = ids_list.index(eoi_id, img + 1)
        except ValueError:
            break
        payload = ids_list[img + 1 : eoi]
        height = payload.count(eol_id) + 1
        width = (len(payload) - (height - 1)) // height
        if width <= 0 or height * width + height - 1 != len(payload) or any(t < visual_offset for t in payload if t != eol_id):
            i = eoi + 1
            continue
        spans.append(ImageSpan(i, img, eoi, height, width))
        i = eoi + 1
    return spans


@dataclass
class ScanARLayout:
    """Per-position tensors describing one training sequence with commit copies appended."""

    input_ids: torch.Tensor  # [L'] original ids followed by commit copies
    position_ids: torch.Tensor  # [L'] commit copies reuse row-0 positions
    kind: torch.Tensor  # [L']
    row_start: torch.Tensor  # [L'] for visual rows >= 1 and commit copies (copy start)
    row_end: torch.Tensor  # [L']
    context_end: torch.Tensor  # [L'] commit copies: real keys < context_end are visible
    source: torch.Tensor  # [L] index of the hidden state that predicts token t (-1 = no prediction)

    @property
    def length(self) -> int:
        return int(self.input_ids.numel())


def build_layout(ids: torch.Tensor, spans: list[ImageSpan], position_ids: torch.Tensor | None = None) -> ScanARLayout:
    """Build the ScanAR training layout for one sequence. Images with height 1 need no commit copy."""
    n = int(ids.numel())
    pos = torch.arange(n) if position_ids is None else position_ids.clone()
    extra_ids, extra_pos = [], []
    kind = torch.full((n,), KIND_NORMAL, dtype=torch.long)
    idx = torch.arange(n)
    row_start, row_end = idx.clone(), idx.clone()
    context_end = torch.zeros(n, dtype=torch.long)
    source = idx - 1  # default: next-token prediction
    copy_meta = []  # (copy_start, width, first_visual)
    cursor = n
    for sp in spans:
        vis = sp.visual_positions()  # [H, W]
        kind[vis.flatten()] = KIND_VISUAL
        for r in range(1, sp.height):
            row_start[vis[r]] = vis[r, 0]
            row_end[vis[r]] = vis[r, -1]
        if sp.height > 1:
            row0 = vis[0]
            extra_ids.append(ids[row0])
            extra_pos.append(pos[row0])
            copy_meta.append((cursor, sp.width, int(row0[0])))
            source[vis[1]] = cursor + torch.arange(sp.width)
            cursor += sp.width
        if sp.height > 2:
            source[vis[2:].flatten()] = vis[1:-1].flatten()
    source[0] = -1
    m = cursor - n
    if m:
        kind = torch.cat([kind, torch.full((m,), KIND_COMMIT, dtype=torch.long)])
        row_start = torch.cat([row_start, torch.zeros(m, dtype=torch.long)])
        row_end = torch.cat([row_end, torch.zeros(m, dtype=torch.long)])
        context_end = torch.cat([context_end, torch.zeros(m, dtype=torch.long)])
        for start, width, first_visual in copy_meta:
            sl = slice(start, start + width)
            row_start[sl], row_end[sl], context_end[sl] = start, start + width - 1, first_visual
        ids = torch.cat([ids, *extra_ids])
        pos = torch.cat([pos, *extra_pos])
    return ScanARLayout(ids, pos, kind, row_start, row_end, context_end, source)


def allowed(q: torch.Tensor, k: torch.Tensor, kind: torch.Tensor, row_start: torch.Tensor, row_end: torch.Tensor,
            context_end: torch.Tensor, row0_marker: torch.Tensor | None = None) -> torch.Tensor:
    """Attention rule as a ``mask_mod``-compatible elementwise function (broadcasts over q, k).

    ``row_start == q`` for row-0 visual tokens and non-visual tokens, so the visual branch reduces
    to causal for them.
    """
    qk, kk = kind[q], kind[k]
    k_real = (kk == KIND_NORMAL) | (kk == KIND_VISUAL)
    causal = k_real & (k <= q)
    rs, re_ = row_start[q], row_end[q]
    in_row = k_real & (k >= rs) & (k <= re_)
    visual = (qk == KIND_VISUAL) & ((k_real & (k < rs)) | in_row)
    commit = (qk == KIND_COMMIT) & ((k_real & (k < context_end[q])) | ((kk == KIND_COMMIT) & (k >= rs) & (k <= re_)))
    normal = (qk == KIND_NORMAL) & causal
    pad = (qk == KIND_PAD) & (k == q)
    return normal | visual | commit | pad


def dense_mask(layout: ScanARLayout) -> torch.Tensor:
    """[L', L'] boolean mask (True = attend). For tests and small sequences."""
    n = layout.length
    q = torch.arange(n).view(-1, 1)
    k = torch.arange(n).view(1, -1)
    return allowed(q, k, layout.kind, layout.row_start, layout.row_end, layout.context_end)
