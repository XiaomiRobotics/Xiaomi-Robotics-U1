"""Command-line generation.

    xr-u1-generate --model Xiaomi-Robotics-U1-ScanAR --vision-tokenizer BAAI/Emu3.5-VisionTokenizer \\
        --task scene_edit --instruction "Add a yellow rubber duck on the white table." --images examples/assets/g1_white_table_head.jpg examples/assets/g1_white_table_left.jpg examples/assets/g1_white_table_right.jpg --out outputs/

    xr-u1-generate --model Xiaomi-Robotics-U1 --vision-tokenizer ... --engine vllm --tp 2 \\
        --task scene_gen --arm "AgiBot G1" --instruction "$(cat scene.txt)" --out outputs/
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from PIL import Image

from . import prompts


def build_task(a) -> prompts.TaskPrompt:
    images = [Image.open(p).convert("RGB") for p in a.images]
    if a.task == "t2i":
        return prompts.t2i(a.instruction, None if a.aspect_ratio == "auto" else a.aspect_ratio, a.image_area)
    if a.task == "x2i":
        return prompts.x2i(a.instruction, images)
    if a.task == "scene_gen":
        proprio = json.loads(Path(a.proprio).read_text()) if a.proprio else None
        return prompts.scene_gen(a.arm, a.instruction, proprio)
    return prompts.scene_edit(a.instruction, images)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--vision-tokenizer", required=True)
    ap.add_argument("--task", choices=list(prompts.TASKS), required=True)
    ap.add_argument("--instruction", required=True, help="prompt / scene description / edit instruction")
    ap.add_argument("--images", nargs="*", default=[], help="input images (x2i, scene_edit)")
    ap.add_argument("--arm", default="AgiBot G1", help="scene_gen robot arm type")
    ap.add_argument("--proprio", help="scene_gen: JSON file with the six proprio keys (default: a default pose)")
    ap.add_argument("--aspect-ratio", default="1:1", help="t2i: one of %s or auto" % list(prompts.ASPECT_RATIOS))
    ap.add_argument("--image-area", type=int, default=1024 * 1024, help="t2i output area in pixels")
    ap.add_argument("--engine", choices=["hf", "vllm"], default="hf")
    ap.add_argument("--tp", type=int, default=1, help="vllm tensor parallel size")
    ap.add_argument("--guidance-scale", type=float)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--out", default="outputs")
    a = ap.parse_args(argv)

    task = build_task(a)
    input_sizes = [Image.open(p).size for p in a.images]
    t0 = time.time()
    if a.engine == "hf":
        from .generation.hf import U1Generator

        gen = U1Generator.from_pretrained(a.model, a.vision_tokenizer)
        t1 = time.time()
        sampling = gen.default_sampling(task).update(guidance_scale=a.guidance_scale, seed=a.seed)
        out = gen.generate(task, sampling)
    else:
        from .vllm.engine import U1VLLMEngine

        eng = U1VLLMEngine(a.model, a.vision_tokenizer, tensor_parallel_size=a.tp)
        t1 = time.time()
        sampling = eng.default_sampling(task).update(guidance_scale=a.guidance_scale, seed=a.seed)
        out = eng.generate([task], [sampling])[0]
    t2 = time.time()
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    names = list(prompts.SCENE_GEN_VIEWS) if task.task == "scene_gen" else [f"image_{i}" for i in range(len(out.images))]
    for i, (name, img) in enumerate(zip(names, out.images)):
        if task.task in ("scene_edit", "x2i") and input_sizes:  # back to the input view size
            size = input_sizes[min(i, len(input_sizes) - 1)]
            if img.size != size:
                img = img.resize(size, Image.LANCZOS)
        img.save(out_dir / f"{name}.png")
    print(f"{len(out.images)} image(s) -> {out_dir}: generation {t2 - t1:.1f}s (model loading {t1 - t0:.1f}s)")


if __name__ == "__main__":
    main()
