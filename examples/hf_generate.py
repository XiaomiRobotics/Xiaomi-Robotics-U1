"""Generate with transformers: scene editing, scene generation and text-to-image.

    python examples/hf_generate.py --model Xiaomi-Robotics-U1-ScanAR --vision-tokenizer BAAI/Emu3.5-VisionTokenizer
"""
import argparse
from pathlib import Path

from PIL import Image

from xr_u1 import prompts
from xr_u1.generation.hf import U1Generator

ASSETS = Path(__file__).parent / "assets"
SCENE = ("Workspace: A light wooden table with a smooth matte surface.\n"
         "Objects: A red ceramic bowl sits at the center of the workspace. Two green apples lie to the left of the bowl. "
         "A stainless steel spoon rests on the right side of the workspace. A folded white napkin lies behind the bowl.\n"
         "Lighting: Warm overhead light casts soft shadows beneath the objects.\n"
         "Background: A plain off-white wall with a dark wooden cabinet in the distance.")

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--vision-tokenizer", required=True)
ap.add_argument("--out", default="outputs/hf")
a = ap.parse_args()

gen = U1Generator.from_pretrained(a.model, vision_tokenizer=a.vision_tokenizer)
views = [Image.open(ASSETS / f"g1_white_table_{v}.jpg") for v in ("head", "left", "right")]
tasks = {
    "scene_edit": prompts.scene_edit("Change the lighting to cold blue moonlight.", views),
    "scene_gen": prompts.scene_gen("AgiBot G1", SCENE),  # proprio omitted: a default pose is used
    "t2i": prompts.t2i("An orange cat sleeping on a sunny windowsill", aspect_ratio="4:3", image_area=512 * 512),
}
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
for name, task in tasks.items():
    result = gen.generate(task, gen.default_sampling(task).update(seed=0))
    for i, img in enumerate(result.images):
        img.save(out / f"{name}_{i}.png")
    print(f"{name}: {len(result.images)} image(s), {result.stats.seconds:.1f}s")
