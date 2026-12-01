"""Turn prompts + images into token ids and generated ids back into images.

Images enter the sequence as
    <|image start|>H*W<|image token|> row_0 <|extra_200|> row_1 ... row_{H-1} <|image end|>
where every row holds W visual tokens (id = visual_offset + IBQ code). In a prompt string an input
image is written as ``<|VIS_PLH|>``; :meth:`U1Processor.encode` swaps each placeholder for the image's
token ids. This is identical to tokenizing the fully expanded string (special tokens split the text
the same way) but avoids building megabyte-long strings.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence, Union

import torch
from PIL import Image

from .tokens import IDS, VIS_PLACEHOLDER

ImageLike = Union[Image.Image, torch.Tensor]  # PIL image or IBQ code grid [h, w]


# ---------------------------------------------------------------------------- image size
def target_size(width: int, height: int, area: int, multiple: int = 16) -> tuple[int, int]:
    """Size with about ``area`` pixels, the input aspect ratio, and sides rounded to ``multiple``."""
    ratio = width / height
    new_h = int((area / ratio) ** 0.5)
    new_w = int(new_h * ratio)
    new_h = (new_h + multiple // 2) // multiple * multiple
    new_w = (new_w + multiple // 2) // multiple * multiple
    return max(new_w, multiple), max(new_h, multiple)


def resize_for_model(image: Image.Image, area: int = 512 * 512, size: Optional[tuple[int, int]] = None) -> Image.Image:
    """Bicubic resize to ``size`` or to :func:`target_size` of ``area``."""
    size = size or target_size(*image.size, area)
    image = image.convert("RGB")
    return image if image.size == size else image.resize(size, Image.BICUBIC)


# ---------------------------------------------------------------------------- sequences
@dataclass
class EncodedPrompt:
    input_ids: list[int]
    position_ids: Optional[list[int]] = None  # None = contiguous 0..L-1

    def __len__(self) -> int:
        return len(self.input_ids)

    def positions(self) -> list[int]:
        return self.position_ids if self.position_ids is not None else list(range(len(self.input_ids)))


@dataclass
class GeneratedOutput:
    token_ids: list[int]
    grids: list[torch.Tensor] = field(default_factory=list)  # IBQ code grids [h, w]
    images: list[Image.Image] = field(default_factory=list)
    text: str = ""


class U1Processor:
    """Tokenizer + IBQ vision tokenizer glue shared by all inference backends."""

    def __init__(self, tokenizer, vision_tokenizer=None, input_image_area: int = 512 * 512):
        self.tokenizer = tokenizer
        self.vq = vision_tokenizer
        self.input_image_area = input_image_area
        self._header_cache: dict[tuple[int, int], list[int]] = {}

    # ------------------------------------------------------------------ text
    def encode_text(self, text: str) -> list[int]:
        if hasattr(self.tokenizer, "encode_text"):
            return self.tokenizer.encode_text(text)
        return self.tokenizer.encode(text, add_special_tokens=False)

    def header_ids(self, height: int, width: int) -> list[int]:
        """``<|image start|>H*W<|image token|>``."""
        key = (height, width)
        if key not in self._header_cache:
            self._header_cache[key] = [IDS.boi, *self.encode_text(f"{height}*{width}"), IDS.img]
        return self._header_cache[key]

    def parse_header(self, ids: Sequence[int]) -> tuple[int, int]:
        """Token ids between BOI and IMG -> (H, W)."""
        text = self.tokenizer.decode(list(ids))
        h, _, w = text.partition("*")
        return int(h), int(w)

    # ---------------------------------------------------------------- images
    def encode_image(self, image: ImageLike, area: Optional[int] = None, size: Optional[tuple[int, int]] = None) -> torch.Tensor:
        """PIL image -> IBQ code grid [h, w]; a grid passes through unchanged."""
        if isinstance(image, torch.Tensor):
            return image.long().cpu()
        if self.vq is None:
            raise ValueError("a vision tokenizer is required to encode images")
        return self.vq.encode_image(resize_for_model(image, area or self.input_image_area, size))

    def image_ids(self, grid: torch.Tensor) -> list[int]:
        """Code grid [h, w] -> full image block token ids."""
        h, w = grid.shape
        rows = (grid.long() + IDS.visual_offset).tolist()
        ids = list(self.header_ids(h, w))
        for r, row in enumerate(rows):
            ids.extend(row)
            if r < h - 1:
                ids.append(IDS.eol)
        ids.append(IDS.eoi)
        return ids

    def decode_grid(self, grid: torch.Tensor) -> Image.Image:
        if self.vq is None:
            raise ValueError("a vision tokenizer is required to decode images")
        return self.vq.decode_image(grid)

    # ---------------------------------------------------------------- prompts
    def encode(self, prompt: str, images: Sequence[ImageLike] = (), add_bos: bool = True, **image_kwargs) -> EncodedPrompt:
        """Prompt string with ``<|VIS_PLH|>`` markers + images -> token ids."""
        pieces = prompt.split(VIS_PLACEHOLDER)
        if len(pieces) - 1 != len(images):
            raise ValueError(f"prompt has {len(pieces) - 1} {VIS_PLACEHOLDER} markers but {len(images)} images were given")
        ids: list[int] = []
        for i, piece in enumerate(pieces):
            if piece:
                ids.extend(self.encode_text(piece))
            if i < len(images):
                ids.extend(self.image_ids(self.encode_image(images[i], **image_kwargs)))
        if add_bos and (not ids or ids[0] != IDS.bos):
            ids.insert(0, IDS.bos)
        return EncodedPrompt(ids)

    def instruction_free_prompt(self, cond: EncodedPrompt) -> EncodedPrompt:
        """Unconditional branch used by ScanAR training / evaluation.

        Keeps the task context before the first instruction marker, every input image block and the
        final ``<|extra_100|>``; drops the instruction text. Position ids are the ones the kept tokens
        have in ``cond`` so the generated image sits at the same absolute positions in both branches.
        """
        tokens = cond.input_ids
        try:
            sup = tokens.index(IDS.bss)
        except ValueError as exc:
            raise ValueError("prompt must end with <|extra_100|>") from exc
        cut = None
        for marker in _INSTRUCTION_MARKERS:
            pat = self.encode_text(marker)
            pos = _find(tokens[:sup], pat)
            if pos is not None:
                boundary = pos + len(pat) if marker.strip() == "USER:" else pos
                cut = boundary if cut is None else min(cut, boundary)
        if cut is None:
            boi = _find(tokens[:sup], [IDS.boi])
            cut = boi if boi is not None else sup
        if cut <= 0:
            raise ValueError("unconditional task prefix is empty")
        keep = list(range(cut))
        i = cut
        while i < sup:
            if tokens[i] == IDS.boi:
                j = tokens.index(IDS.eoi, i + 1, sup)
                keep.extend(range(i, j + 1))
                i = j + 1
            else:
                i += 1
        keep.append(sup)
        base = cond.positions()
        return EncodedPrompt([tokens[k] for k in keep], [base[k] for k in keep])

    # ---------------------------------------------------------------- outputs
    def split_output(self, token_ids: Sequence[int]) -> tuple[list[torch.Tensor], str]:
        """Generated ids -> (code grids of complete images, text outside images)."""
        grids, text_ids, i, n = [], [], 0, len(token_ids)
        while i < n:
            t = token_ids[i]
            if t != IDS.boi:
                if t not in (IDS.ess, IDS.eos):
                    text_ids.append(t)
                i += 1
                continue
            try:
                img = token_ids.index(IDS.img, i + 1)
                eoi = token_ids.index(IDS.eoi, img + 1)
            except ValueError:
                break  # truncated image
            h, w = self.parse_header(token_ids[i + 1 : img])
            body = [x for x in token_ids[img + 1 : eoi] if x != IDS.eol]
            if len(body) == h * w:
                grids.append(torch.tensor(body, dtype=torch.long).view(h, w) - IDS.visual_offset)
            i = eoi + 1
        return grids, self.tokenizer.decode(text_ids) if text_ids else ""

    def postprocess(self, token_ids: Sequence[int], decode_images: bool = True) -> GeneratedOutput:
        grids, text = self.split_output(list(token_ids))
        images = [self.decode_grid(g) for g in grids] if decode_images and self.vq is not None else []
        return GeneratedOutput(list(token_ids), grids, images, text)


_INSTRUCTION_MARKERS = (
    " USER:", "USER:",
    " Edit Instruction:", "Edit Instruction:",
    " Instruction:", "Instruction:", " Instruction", "Instruction",
    " Scene Description:", "Scene Description:",
    " Image Style:", "Image Style:",
    " Edit Content:", "Edit Content:",
)


def _find(tokens: Sequence[int], pattern: Sequence[int]) -> Optional[int]:
    n, m = len(tokens), len(pattern)
    if m == 0:
        return None
    first = pattern[0]
    for i in range(n - m + 1):
        if tokens[i] == first and list(tokens[i : i + m]) == list(pattern):
            return i
    return None
