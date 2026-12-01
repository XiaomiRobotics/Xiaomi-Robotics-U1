"""Training data: Megatron indexed (.bin/.idx) token sequences, one sample per record.

Each record is a token sequence ``<|extra_203|> prompt <|extra_100|> target <|extra_101|> <|extra_204|>``
with images already expanded to IBQ visual tokens, right-padded with ``<|endoftext|>``. Records are
drawn from a weighted blend of sources with replacement; the draw for (rank, step, micro-batch) is a
pure function of the seed, so resuming needs no data-loader state.

Data config (YAML or JSON)::

    datasets:
      - {path: /data/edit/packed_8k, weight: 3.0}     # directory of *.bin/*.idx pairs, or a single prefix
      - {path: /data/scene_gen/packed_8k, weight: 1.0}
"""
from __future__ import annotations

import bisect
import json
import random
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional

import numpy as np
import torch
from torch.utils.data import IterableDataset, get_worker_info

from ..scanar import rules
from ..tokens import IDS

_HEADER = b"MMIDIDX\x00\x00"
_DTYPES = {1: np.uint8, 2: np.int8, 3: np.int16, 4: np.int32, 5: np.int64, 6: np.float64, 7: np.float32, 8: np.uint16}


class IndexedFile:
    """Reader for one Megatron MMIDIDX ``prefix.idx`` / ``prefix.bin`` pair (memory-mapped)."""

    def __init__(self, prefix: str):
        self.prefix = prefix
        with open(f"{prefix}.idx", "rb") as f:
            if f.read(9) != _HEADER:
                raise ValueError(f"not a Megatron index: {prefix}.idx")
            (version,) = struct.unpack("<Q", f.read(8))
            (code,) = struct.unpack("<B", f.read(1))
            (n,) = struct.unpack("<Q", f.read(8))
            (_docs,) = struct.unpack("<Q", f.read(8))
            if version != 1:
                raise ValueError(f"unsupported index version {version}")
            self.lengths = np.fromfile(f, np.int32, n)
            self.pointers = np.fromfile(f, np.int64, n)
        self.dtype = np.dtype(_DTYPES[code])
        self._bin: Optional[np.memmap] = None

    def __len__(self) -> int:
        return len(self.lengths)

    def __getitem__(self, i: int) -> np.ndarray:
        if self._bin is None:  # open lazily so the object pickles into data-loader workers
            self._bin = np.memmap(f"{self.prefix}.bin", mode="r", dtype=self.dtype)
        start = int(self.pointers[i]) // self.dtype.itemsize
        return np.array(self._bin[start : start + int(self.lengths[i])], dtype=np.int64)


class IndexedWriter:
    """Writer for the format :class:`IndexedFile` reads (Megatron MMIDIDX v1, one document per record).

        with IndexedWriter("data/t2i/part_000") as w:
            w.add(token_ids)
    """

    def __init__(self, prefix: str, dtype=np.int32):
        self.prefix = prefix
        self.dtype = np.dtype(dtype)
        self.code = next(k for k, v in _DTYPES.items() if np.dtype(v) == self.dtype)
        Path(prefix).parent.mkdir(parents=True, exist_ok=True)
        self._bin = open(f"{prefix}.bin", "wb")
        self.lengths: list[int] = []

    def add(self, tokens) -> None:
        arr = np.asarray(tokens, dtype=self.dtype)
        if arr.ndim != 1 or not arr.size:
            raise ValueError("a record must be a non-empty 1-D token sequence")
        self._bin.write(arr.tobytes(order="C"))
        self.lengths.append(int(arr.size))

    def close(self) -> None:
        self._bin.close()
        lengths = np.array(self.lengths, dtype=np.int32)
        pointers = np.zeros(len(lengths), dtype=np.int64)
        if len(lengths) > 1:
            pointers[1:] = np.cumsum(lengths[:-1].astype(np.int64)) * self.dtype.itemsize
        with open(f"{self.prefix}.idx", "wb") as f:
            f.write(_HEADER)
            f.write(struct.pack("<Q", 1))
            f.write(struct.pack("<B", self.code))
            f.write(struct.pack("<Q", len(lengths)))
            f.write(struct.pack("<Q", len(lengths) + 1))
            f.write(lengths.tobytes(order="C"))
            f.write(pointers.tobytes(order="C"))
            f.write(np.arange(len(lengths) + 1, dtype=np.int64).tobytes(order="C"))  # doc_idx

    def __enter__(self) -> "IndexedWriter":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def resolve_prefixes(path: str) -> list[str]:
    p = Path(path)
    if p.is_dir():
        prefixes = sorted(str(f.with_suffix("")) for f in p.glob("*.idx"))
    else:
        prefixes = [str(p.with_suffix("")) if p.suffix in (".idx", ".bin") else str(p)]
    if not prefixes:
        raise FileNotFoundError(f"no .idx files under {path}")
    return prefixes


@dataclass
class Source:
    path: str
    weight: float
    files: list[IndexedFile]
    cum: list[int]  # cumulative record counts

    @classmethod
    def open(cls, path: str, weight: float) -> "Source":
        files = [IndexedFile(p) for p in resolve_prefixes(path)]
        return cls(path, weight, files, list(np.cumsum([len(f) for f in files])))

    def __len__(self) -> int:
        return self.cum[-1]

    def get(self, i: int) -> np.ndarray:
        k = bisect.bisect_right(self.cum, i)
        return self.files[k][i - (self.cum[k - 1] if k else 0)]


def load_data_config(path: str) -> list[dict]:
    text = Path(path).read_text()
    if path.endswith((".yaml", ".yml")):
        import yaml

        cfg = yaml.safe_load(text)
    else:
        cfg = json.loads(text)
    return cfg["datasets"] if isinstance(cfg, dict) else cfg


# --------------------------------------------------------------------------- samples
def supervised_mask(tokens: torch.Tensor) -> torch.Tensor:
    """Targets: every token after <|extra_100|> up to and including <|extra_101|>, plus EOS; never padding.

    <|extra_100|> itself ends the prompt and is not a target.
    """
    starts, ends = tokens.eq(IDS.bss), tokens.eq(IDS.ess)
    mask = (starts.cumsum(0) > ends.cumsum(0)) & ~starts
    mask |= ends | tokens.eq(IDS.eos)
    return mask & tokens.ne(IDS.pad)


@dataclass
class Sample:
    input_ids: torch.Tensor  # [L]
    labels: torch.Tensor  # [L] next-token targets aligned with input_ids (label[t] = token t, -100 = ignore)
    position_ids: torch.Tensor  # [L]
    source: torch.Tensor  # [L] hidden index predicting token t (-1 = none)
    is_visual: torch.Tensor  # [L] bool, target is a visual token
    layout: Optional[rules.ScanARLayout] = None  # ScanAR only (input_ids/position_ids above include commit copies)
    real_len: int = 0  # tokens before commit copies / padding


def build_sample(tokens: np.ndarray | torch.Tensor, objective: str, max_len: int) -> Sample:
    t = torch.as_tensor(tokens, dtype=torch.long)
    nonpad = torch.nonzero(t.ne(IDS.pad))
    t = t[: int(nonpad[-1]) + 1] if len(nonpad) else t[:1]
    t = t[:max_len]
    n = int(t.numel())
    labels = t.masked_fill(~supervised_mask(t), -100)
    is_visual = t >= IDS.visual_offset
    if objective == "ar":
        src = torch.arange(n) - 1
        return Sample(t, labels, torch.arange(n), src, is_visual, None, n)
    # ScanAR: only images inside the supervised segment use the row rule; inputs images stay causal.
    try:
        bss = int(torch.nonzero(t.eq(IDS.bss))[0])
    except IndexError:
        bss = n
    spans = [s for s in rules.find_images(t, IDS.boi, IDS.img, IDS.eoi, IDS.eol, IDS.visual_offset) if s.boi > bss]
    lay = rules.build_layout(t, spans)
    return Sample(lay.input_ids, labels, lay.position_ids, lay.source, is_visual, lay, n)


class BlendedDataset(IterableDataset):
    """Infinite weighted-with-replacement stream; deterministic in (seed, rank, index)."""

    def __init__(self, datasets: list[dict], objective: str, max_len: int, seed: int = 0, rank: int = 0,
                 world_size: int = 1, start_index: int = 0):
        self.sources = [Source.open(d["path"], float(d.get("weight", 1.0))) for d in datasets]
        w = np.array([s.weight for s in self.sources], dtype=np.float64)
        self.probs = (w / w.sum()).tolist()
        self.objective, self.max_len = objective, max_len
        self.seed, self.rank, self.world_size = seed, rank, world_size
        self.start_index = start_index

    def sample_at(self, index: int) -> Sample:
        """Records longer than ``max_len`` would lose (part of) their target and are redrawn, as are
        records without supervised tokens (their loss would have no gradient)."""
        rng = random.Random(hash((self.seed, self.rank, index)) & 0xFFFFFFFF)
        for _ in range(1000):
            src = rng.choices(self.sources, weights=self.probs)[0]
            tokens = src.get(rng.randrange(len(src)))
            nonpad = np.flatnonzero(tokens != IDS.pad)
            if not len(nonpad) or nonpad[-1] + 1 > self.max_len:
                continue
            s = build_sample(tokens, self.objective, self.max_len)
            if bool(s.labels.ne(-100).any()):
                return s
        raise RuntimeError(f"no usable record within max_len={self.max_len} after 1000 draws; check the data")

    def __iter__(self) -> Iterator[Sample]:
        info = get_worker_info()
        wid, nw = (info.id, info.num_workers) if info else (0, 1)
        i = self.start_index + wid
        while True:
            yield self.sample_at(i)
            i += nw

    def describe(self) -> str:
        return "\n".join(f"  {s.weight:8.3f}  {len(s):>9d} records  {s.path}" for s in self.sources)


def collate(batch: list[Sample]) -> list[Sample]:
    return batch  # micro-batch size 1 per GPU; samples have different lengths and masks
