"""Turn open image datasets into U1 training records (Megatron ``.bin``/``.idx``).

Two sources are supported, both MIT-licensed on the Hugging Face Hub:

    t2i   jackyhate/text-to-image-2M     webdataset tars of (jpg, json{"prompt"})
    x2i   TIGER-Lab/OmniEdit-Filtered-1.2M  parquet with src_img / edited_img / edited_prompt_list

Each record is the inference prompt of :mod:`xr_u1.prompts` followed by the target image and
``<|extra_101|><|extra_204|>``, i.e. ``<|extra_203|> prompt <|extra_100|> target <|extra_101|><|extra_204|>``
with every image expanded to IBQ visual tokens. Run one process per GPU with ``--shard i --num-shards n``:

    huggingface-cli download jackyhate/text-to-image-2M --repo-type dataset --include "data_1024_10K/*" --local-dir raw/t2i
    huggingface-cli download TIGER-Lab/OmniEdit-Filtered-1.2M --repo-type dataset \\
        --include "data/train-0000[01]-of-00571.parquet" --local-dir raw/omniedit
    for i in 0 1; do
      CUDA_VISIBLE_DEVICES=$i python scripts/prepare_data.py --task t2i --inputs raw/t2i/data_1024_10K/*.tar \\
          --model Xiaomi-Robotics-U1 --vision-tokenizer BAAI/Emu3.5-VisionTokenizer --out data/t2i --shard $i --num-shards 2 &
    done; wait

Then list the output directories in a data config (see ``configs/data/open_t2i_edit.yaml``).
"""
from __future__ import annotations

import argparse
import io
import json
import tarfile
import time
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image

from xr_u1 import prompts
from xr_u1.tokens import IDS


def iter_t2i(paths: list[str]) -> Iterator[tuple[str, list[Image.Image], Image.Image]]:
    """(prompt, inputs, target) from webdataset tars; members sharing a key are grouped."""
    for path in paths:
        with tarfile.open(path) as tar:
            cur, parts = None, {}
            for m in tar:
                if not m.isfile():
                    continue
                key, _, ext = m.name.rpartition(".")
                if key != cur and parts:
                    yield from _t2i_record(parts)
                    parts = {}
                cur = key
                parts[ext.lower()] = tar.extractfile(m).read()
            if parts:
                yield from _t2i_record(parts)


def _t2i_record(parts: dict) -> Iterator:
    img = next((parts[e] for e in ("jpg", "jpeg", "png", "webp") if e in parts), None)
    meta = json.loads(parts["json"]) if "json" in parts else {}
    text = (meta.get("prompt") or parts.get("txt", b"").decode()).strip()
    if img is not None and text:
        yield text, [], Image.open(io.BytesIO(img)).convert("RGB")


def iter_x2i(paths: list[str], min_score: float) -> Iterator[tuple[str, list[Image.Image], Image.Image]]:
    import pyarrow.parquet as pq

    cols = ["src_img", "edited_img", "edited_prompt_list", "o_score"]
    for path in paths:
        f = pq.ParquetFile(path)
        for rg in range(f.num_row_groups):
            for row in f.read_row_group(rg, columns=cols).to_pylist():
                texts = [t.strip() for t in (row["edited_prompt_list"] or []) if t and t.strip()]
                if not texts or (row["o_score"] is not None and row["o_score"] < min_score):
                    continue
                src = Image.open(io.BytesIO(row["src_img"]["bytes"])).convert("RGB")
                dst = Image.open(io.BytesIO(row["edited_img"]["bytes"])).convert("RGB")
                yield texts[0], [src], dst


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", choices=["t2i", "x2i"], required=True)
    ap.add_argument("--inputs", nargs="+", required=True, help="t2i: .tar files; x2i: .parquet files")
    ap.add_argument("--model", required=True, help="U1 checkpoint directory (for the tokenizer)")
    ap.add_argument("--vision-tokenizer", required=True)
    ap.add_argument("--out", required=True, help="output directory; writes part_<shard>.bin/.idx")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0, help="stop after this many records in this shard (0 = all)")
    ap.add_argument("--target-area", type=int, help="target image area in pixels (default: t2i 1024², x2i 512²)")
    ap.add_argument("--max-len", type=int, default=8192, help="drop records longer than this")
    ap.add_argument("--min-score", type=float, default=0.0, help="x2i: minimum OmniEdit o_score")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    import torch
    from transformers import AutoTokenizer

    from xr_u1.models.vision_tokenizer import IBQ
    from xr_u1.processing import U1Processor
    from xr_u1.train.data import IndexedFile, IndexedWriter

    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    proc = U1Processor(tok, IBQ.from_pretrained(a.vision_tokenizer, device=a.device))
    target_area = a.target_area or (1024 * 1024 if a.task == "t2i" else prompts.INPUT_IMAGE_AREA)
    items = iter_t2i(a.inputs) if a.task == "t2i" else iter_x2i(a.inputs, a.min_score)
    prefix = str(Path(a.out) / f"part_{a.shard:03d}")
    n = skipped = 0
    lengths = []
    t0 = time.time()
    with IndexedWriter(prefix) as w, torch.inference_mode():
        for i, (text, inputs, target) in enumerate(items):
            if i % a.num_shards != a.shard:
                continue
            if "<|" in text:
                skipped += 1
                continue
            task = prompts.t2i(text, aspect_ratio=None) if a.task == "t2i" else prompts.x2i(text, inputs)
            ids = proc.encode(task.prompt, inputs).input_ids  # ends with <|extra_100|>
            ids += proc.image_ids(proc.encode_image(target, area=target_area)) + [IDS.ess, IDS.eos]
            if len(ids) > a.max_len:
                skipped += 1
                continue
            w.add(ids)
            lengths.append(len(ids))
            n += 1
            if n % 200 == 0:
                print(f"[shard {a.shard}] {n} records, {n / (time.time() - t0):.1f}/s, mean len {np.mean(lengths):.0f}", flush=True)
            if a.limit and n >= a.limit:
                break
    # read back and check the record structure
    f = IndexedFile(prefix)
    assert len(f) == n
    for j in {0, n // 2, n - 1} if n else ():
        rec = f[j]
        assert rec[0] == IDS.bos and rec[-1] == IDS.eos and rec[-2] == IDS.ess and (rec == IDS.bss).sum() == 1
    stats = {"task": a.task, "records": n, "skipped": skipped, "tokens": int(np.sum(lengths)) if lengths else 0,
             "mean_len": float(np.mean(lengths)) if lengths else 0, "max_len": int(np.max(lengths)) if lengths else 0,
             "seconds": round(time.time() - t0, 1)}
    Path(f"{prefix}.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
