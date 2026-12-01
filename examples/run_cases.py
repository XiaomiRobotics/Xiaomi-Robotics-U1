"""Run the example cases in ``examples/cases.json`` (5 per task) with transformers or vLLM.

    python examples/run_cases.py --model Xiaomi-Robotics-U1-ScanAR --vision-tokenizer BAAI/Emu3.5-VisionTokenizer \\
        --engine hf --out outputs/cases/scanar_hf
    python examples/run_cases.py --model Xiaomi-Robotics-U1 --vision-tokenizer BAAI/Emu3.5-VisionTokenizer \\
        --engine vllm --tasks t2i scene_edit --out outputs/cases/ar_vllm

Writes ``<out>/<case id>/<view>.png`` and one JSON line per case in ``<out>/results.jsonl`` with the
generation time. With ``--engine vllm`` each case is first run alone (latency), then the five cases
of a task are submitted together (``batch_seconds`` in ``<out>/batch.jsonl``).
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

from PIL import Image

from xr_u1 import prompts

HERE = Path(__file__).parent
ASSETS = HERE / "assets"
TASK_ORDER = ("t2i", "x2i", "scene_gen", "scene_edit")


def load_cases(path: Path, tasks) -> list[tuple[str, dict]]:
    data = json.loads(path.read_text())
    return [(t, c) for t in tasks for c in data[t]]


def build(task: str, case: dict) -> prompts.TaskPrompt:
    if task == "t2i":
        return prompts.t2i(case["prompt"], case.get("aspect_ratio"), case.get("image_area", 1024 * 1024))
    if task == "x2i":
        return prompts.x2i(case["prompt"], [Image.open(ASSETS / f).convert("RGB") for f in case["images"]])
    if task == "scene_gen":
        poses = dict(prompts.default_poses(case["arm"]))
        proprio = poses[case["pose_id"]] if case.get("pose_id") else None
        return prompts.scene_gen(case["arm"], case["scene"], proprio, rng=random.Random(0))
    views = [Image.open(ASSETS / f"{case['scene']}_{v}.jpg").convert("RGB") for v in ("head", "left", "right")]
    return prompts.scene_edit(case["instruction"], views)


def view_names(task: prompts.TaskPrompt, n: int) -> list[str]:
    if task.task in ("scene_gen", "scene_edit"):
        return list(prompts.SCENE_GEN_VIEWS)[:n] if n <= 3 else [f"view_{i}" for i in range(n)]
    return [f"image_{i}" for i in range(n)]


def input_sizes(task_name: str, case: dict) -> list[tuple[int, int]]:
    if task_name == "x2i":
        return [Image.open(ASSETS / f).size for f in case["images"]]
    if task_name == "scene_edit":
        return [Image.open(ASSETS / f"{case['scene']}_{v}.jpg").size for v in ("head", "left", "right")]
    return []


def save(task: prompts.TaskPrompt, images, out_dir: Path, sizes=()) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    names = []
    for i, (name, img) in enumerate(zip(view_names(task, len(images)), images)):
        if sizes:  # back to the input view size
            size = sizes[min(i, len(sizes) - 1)]
            if img.size != size:
                img = img.resize(size, Image.LANCZOS)
        img.save(out_dir / f"{name}.png")
        names.append(f"{name}.png")
    return names


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--vision-tokenizer", required=True)
    ap.add_argument("--engine", choices=["hf", "vllm"], default="hf")
    ap.add_argument("--tp", type=int, default=1, help="vLLM tensor parallel size")
    ap.add_argument("--tasks", nargs="*", default=list(TASK_ORDER), choices=TASK_ORDER)
    ap.add_argument("--cases", default=str(HERE / "cases.json"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ids", nargs="*", help="only these case ids; their rows in an existing results.jsonl are replaced")
    ap.add_argument("--no-batch", action="store_true", help="vLLM: skip the batched run")
    ap.add_argument("--out", default="outputs/cases")
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cases = load_cases(Path(a.cases), a.tasks)
    kept = []
    if a.ids:
        cases = [(t, c) for t, c in cases if c["id"] in a.ids]
        if (out / "results.jsonl").exists():
            kept = [l for l in (out / "results.jsonl").read_text().splitlines() if json.loads(l)["id"] not in a.ids]
    t_load = time.time()
    if a.engine == "hf":
        from xr_u1.generation.hf import U1Generator

        eng = U1Generator.from_pretrained(a.model, vision_tokenizer=a.vision_tokenizer)
        run_one = lambda t, s: eng.generate(t, s)  # noqa: E731
    else:
        from xr_u1.vllm.engine import U1VLLMEngine

        eng = U1VLLMEngine(a.model, vision_tokenizer=a.vision_tokenizer, tensor_parallel_size=a.tp)
        run_one = lambda t, s: eng.generate([t], [s])[0]  # noqa: E731
    print(f"loaded {a.model} ({eng.decoding}, {a.engine}) in {time.time() - t_load:.0f}s", flush=True)

    meta = {"model": Path(a.model).name, "decoding": eng.decoding, "engine": a.engine, "seed": a.seed}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    with open(out / "results.jsonl", "w") as f:
        f.writelines(line + "\n" for line in kept)
        for task_name, case in cases:
            task = build(task_name, case)
            sampling = eng.default_sampling(task).update(seed=a.seed)
            t0 = time.time()
            res = run_one(task, sampling)
            sec = time.time() - t0
            stats = getattr(res, "stats", None)
            row = {"task": task_name, "id": case["id"], "seconds": round(sec, 2),
                   "num_images": len(res.images), "generated_tokens": len(res.token_ids),
                   "grids": [list(g.shape) for g in res.grids],
                   "num_forwards": getattr(stats, "num_forwards", None),
                   "files": save(task, res.images, out / case["id"], input_sizes(task_name, case))}
            f.write(json.dumps(row) + "\n")
            f.flush()
            print(f"{task_name:10s} {case['id']:24s} {sec:7.1f}s  {row['grids']}", flush=True)

    if a.engine == "vllm" and not a.no_batch and not a.ids:  # throughput: the five cases of a task in one batch
        with open(out / "batch.jsonl", "w") as f:
            for task_name in a.tasks:
                group = [c for t, c in cases if t == task_name]
                tasks = [build(task_name, c) for c in group]
                t0 = time.time()
                outs = eng.generate(tasks, [eng.default_sampling(t).update(seed=a.seed) for t in tasks])
                sec = time.time() - t0
                for c, t, r in zip(group, tasks, outs):
                    save(t, r.images, out / "batch" / c["id"], input_sizes(task_name, c))
                row = {"task": task_name, "batch_size": len(tasks), "batch_seconds": round(sec, 2),
                       "per_request_seconds": [round(r.seconds, 2) for r in outs]}
                f.write(json.dumps(row) + "\n")
                print(f"batch {task_name:10s} x{len(tasks)} {sec:7.1f}s", flush=True)


if __name__ == "__main__":  # vLLM may spawn worker processes
    main()
