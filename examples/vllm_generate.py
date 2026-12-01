"""Batched AR or ScanAR generation with the patched vLLM (run `xr-u1-vllm-patch` once first).

    python examples/vllm_generate.py --model Xiaomi-Robotics-U1 --vision-tokenizer BAAI/Emu3.5-VisionTokenizer --tp 1
"""
import argparse
from pathlib import Path

from PIL import Image

from xr_u1 import prompts
from xr_u1.vllm.engine import U1VLLMEngine

ASSETS = Path(__file__).parent / "assets"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--vision-tokenizer", required=True)
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--out", default="outputs/vllm")
    a = ap.parse_args()

    engine = U1VLLMEngine(a.model, vision_tokenizer=a.vision_tokenizer, tensor_parallel_size=a.tp)
    views = [Image.open(ASSETS / f"g1_white_table_{v}.jpg") for v in ("head", "left", "right")]
    tasks = [
        prompts.scene_edit(["Change the lighting to cold blue moonlight.", "Add a yellow rubber duck on the white table."], views),
        prompts.t2i("A cyberpunk street on a rainy night, neon signs reflected in puddles", aspect_ratio="16:9"),
        prompts.x2i("Make the table surface white marble.", views[:1]),
    ]
    outs = engine.generate(tasks, [engine.default_sampling(t).update(seed=0) for t in tasks])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for k, (task, res) in enumerate(zip(tasks, outs)):
        for i, img in enumerate(res.images):
            img.save(out / f"{k}_{task.task}_{i}.png")
        print(f"{task.task}: {len(res.images)} image(s), {res.seconds:.1f}s")


if __name__ == "__main__":  # vLLM may spawn worker processes
    main()
