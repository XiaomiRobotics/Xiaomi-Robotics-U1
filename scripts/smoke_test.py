#!/usr/bin/env python3
"""Send one request per task to a running gateway and save the results.

    python scripts/smoke_test.py --url http://127.0.0.1:8000 \
        --views examples/assets/g1_white_table_{head,left,right}.jpg --out outputs/smoke

``--views`` are three views of one robot scene (ego/head, left wrist, right
wrist), used by x2i (first view) and scene_edit. Each task writes its images
and the full JSON response (without image data) under ``--out/<task>/``.
When the gateway has a VLM configured, ``POST /api/enhance`` (rewrite only) is checked first
for every task; ``--no-enhance`` sends the instructions as given.
"""

import argparse
import base64
import json
import time
from pathlib import Path

import requests

SCENE = ("Workspace: A light wooden table with a smooth matte surface.\n"
         "Objects: A red ceramic bowl sits at the center of the workspace. Two green apples lie to the left of the bowl. "
         "A stainless steel spoon rests on the right side of the workspace. A folded white napkin lies behind the bowl.\n"
         "Lighting: Warm overhead light casts soft shadows beneath the objects.\n"
         "Background: A plain off-white wall with a dark wooden cabinet in the distance.")
CASES = {
    "t2i": {"instruction": "An orange cat sleeping on a sunny windowsill next to a potted plant", "aspect_ratio": "1:1"},
    "x2i": {"instruction": "Make the table surface white marble."},
    "scene_gen": {"instruction": SCENE, "robot_arm_type": "AgiBot G1"},
    "scene_edit": {"instruction": "Change the lighting to cold blue moonlight."},
}


def encode(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--views", nargs=3, type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("outputs/smoke"))
    parser.add_argument("--tasks", nargs="+", default=list(CASES))
    parser.add_argument("--no-enhance", action="store_true", help="do not rewrite instructions with the VLM")
    args = parser.parse_args()
    views = [encode(p) for p in args.views]
    health = requests.get(f"{args.url}/health", timeout=10).json()
    print(f"gateway: backend_ready={health['backend_ready']} vlm_enabled={health['vlm_enabled']} vlm={health['vlm_model']!r}")
    for task in args.tasks:
        if not (health["vlm_enabled"] and not args.no_enhance):
            break
        body = {"task_type": task, "instruction": CASES[task]["instruction"],
                "images": views if task == "scene_edit" else []}
        resp = requests.post(f"{args.url}/api/enhance", json=body, timeout=(10, 600))
        r = resp.json()
        print(f"enhance {task}: HTTP {resp.status_code} enhanced={r.get('enhanced')} {r.get('elapsed_sec')}s "
              f"-> {str(r.get('processed_instruction'))[:120]!r}")
    for task in args.tasks:
        payload = {"task_type": task, **CASES[task], "enhance_prompt": not args.no_enhance}
        if task == "x2i":
            payload["images"] = views[:1]
        elif task == "scene_edit":
            payload["images"] = views
        t0 = time.time()
        resp = requests.post(f"{args.url}/api/generate", json=payload, timeout=(10, 3600))
        out = args.out / task
        out.mkdir(parents=True, exist_ok=True)
        if resp.status_code != 200:
            print(f"{task}: HTTP {resp.status_code} {resp.text[:500]}")
            (out / "error.txt").write_text(resp.text, encoding="utf-8")
            continue
        body = resp.json()
        names = body.get("view_names") or [f"{i:02d}" for i in range(body["num_generated_images"])]
        for name, b64 in zip(names, body.pop("generated_images")):
            (out / f"{name}.png").write_bytes(base64.b64decode(b64))
        (out / "response.json").write_text(json.dumps(body, ensure_ascii=False, indent=2), encoding="utf-8")
        info = body["prompt_info"]
        print(f"{task}: {body['num_generated_images']} image(s) {body['image_sizes']} in {time.time() - t0:.1f}s, "
              f"attempts={body['attempts']}, enhanced={info.get('enhanced')}")
        print(f"    processed: {info.get('processed_instruction')!r}")


if __name__ == "__main__":
    main()
