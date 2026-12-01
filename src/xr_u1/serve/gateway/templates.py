"""Gateway view of the task prompts in :mod:`xr_u1.prompts` (the single source of truth)."""

from __future__ import annotations

from xr_u1 import prompts
from xr_u1.tokens import BOS, BSS as SUP_START, VIS_PLACEHOLDER as VIS  # noqa: F401

SCENE_GEN_VIEWS = prompts.SCENE_GEN_VIEWS
ASPECT_RATIOS = prompts.ASPECT_RATIOS
SIZE_MULTIPLE = 16
IMAGE_AREA_TIERS = (512 * 512, 1024 * 1024)
DEFAULT_IMAGE_AREA = 1024 * 1024
# Input-image area per task (pixels); the generated size is chosen by the model.
IMAGE_AREA = {"x2i": prompts.INPUT_IMAGE_AREA, "scene_edit": prompts.INPUT_IMAGE_AREA}

# Backend request field names (max_tokens instead of max_new_tokens).
DEFAULT_SAMPLING = {
    task: {("max_tokens" if k == "max_new_tokens" else k): v for k, v in values.items()}
    for task, values in prompts.SAMPLING_DEFAULTS.items()
}


def t2i_prompts(text: str) -> tuple[str, str]:
    p = prompts.t2i(text, aspect_ratio=None)
    return p.prompt, p.uncond_prompt


def x2i_prompts(text: str, num_images: int) -> tuple[str, str]:
    p = prompts.x2i(text, [None] * num_images)
    return p.prompt, p.uncond_prompt


def scene_gen_prompts(arm_type: str, scene: str, proprio_json: str) -> tuple[str, str]:
    return prompts.scene_gen_strings(arm_type, scene, proprio_json)


def scene_edit_prompts(instruction: str, num_images: int) -> tuple[str, str, str]:
    p = prompts.scene_edit(instruction, [None] * num_images)
    return p.prompt, p.uncond_prompt, prompts.multi_view_consistency(instruction)


def t2i_grid(image_area: int, aspect_ratio: str) -> tuple[int, int]:
    """(grid_w, grid_h) for the backend size fields."""
    h, w = prompts.t2i_grid(aspect_ratio, image_area)
    return w, h


def t2i_size_fields(grid_w: int, grid_h: int) -> dict[str, int]:
    return {"target_width": grid_w, "target_height": grid_h}
