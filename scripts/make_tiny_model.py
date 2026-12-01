"""Make a small randomly initialized U1-architecture checkpoint for smoke-testing the training pipeline.

It has the U1 tokenizer, vocabulary and special-token config, so data prepared for the 34B model
works unchanged; only the transformer is shrunk.

    python scripts/make_tiny_model.py --like Xiaomi-Robotics-U1 --out checkpoints/u1-tiny
    python scripts/make_tiny_model.py --like Xiaomi-Robotics-U1-ScanAR --out checkpoints/u1-tiny-scanar
"""
import argparse
import json
import shutil
from pathlib import Path

import torch


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--like", required=True, help="U1 checkpoint whose config and tokenizer files are copied")
    ap.add_argument("--out", required=True)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--kv-heads", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    from transformers import AutoModelForCausalLM, Qwen3Config

    src, out = Path(a.like), Path(a.out)
    cfg = json.loads((src / "config.json").read_text())
    cfg.update(num_hidden_layers=a.layers, hidden_size=a.hidden, intermediate_size=a.hidden * 3,
               num_attention_heads=a.heads, num_key_value_heads=a.kv_heads, head_dim=a.hidden // a.heads)
    torch.manual_seed(a.seed)
    model = AutoModelForCausalLM.from_config(Qwen3Config(**cfg), torch_dtype=torch.bfloat16)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out, safe_serialization=True)
    # keep the custom fields (image_token_ids, decoding) exactly as in the source config
    saved = json.loads((out / "config.json").read_text())
    saved.update({k: cfg[k] for k in ("image_token_ids", "decoding") if k in cfg})
    (out / "config.json").write_text(json.dumps(saved, indent=2))
    for f in src.iterdir():
        if f.suffix in (".py", ".tiktoken") or f.name in ("tokenizer_config.json", "generation_config.json"):
            shutil.copyfile(f, out / f.name)
    n = sum(p.numel() for p in model.parameters())
    print(f"wrote {out}: {n / 1e6:.1f}M parameters, decoding={cfg.get('decoding', 'ar')}")


if __name__ == "__main__":
    main()
