"""Task prompts for Xiaomi-Robotics-U1.

Every template reproduces the training text byte for byte (spaces included). A task returns a
:class:`TaskPrompt`: the conditional prompt, the unconditional prompt used for classifier-free
guidance, the input images and default sampling settings. ``<|VIS_PLH|>`` marks an input image.

Tasks
    t2i         text -> image
    x2i         text + image(s) -> image
    scene_gen   robot arm type + scene description + proprioception -> 3 views (head, left wrist, right wrist)
    scene_edit  edit instruction + 1-8 views -> edited views (replace / transfer / lighting / add / remove / move)
"""
from __future__ import annotations

import json
import math
import random
import re
from dataclasses import dataclass, field
from functools import lru_cache
from importlib import resources
from typing import Any, Mapping, Optional, Sequence

from .tokens import BOS, BSS, VIS_PLACEHOLDER as VIS


@dataclass
class TaskPrompt:
    task: str
    prompt: str
    uncond_prompt: str
    images: list = field(default_factory=list)
    sampling: dict = field(default_factory=dict)
    num_output_images: Optional[int] = None
    image_size: Optional[tuple[int, int]] = None  # forced output grid (height, width) in tokens


# ------------------------------------------------------------------------- sampling defaults
# Visual tokens and text tokens are sampled with separate settings. ``guidance_scale`` applies to
# visual tokens only.
SAMPLING_DEFAULTS: dict[str, dict[str, Any]] = {
    "t2i": dict(guidance_scale=2.0, max_new_tokens=32768, text_top_k=1024, text_top_p=0.9, text_temperature=1.0,
                visual_top_k=5120, visual_top_p=1.0, visual_temperature=1.0),
    "scene_gen": dict(guidance_scale=2.0, max_new_tokens=32768, text_top_k=200, text_top_p=0.5, text_temperature=0.7,
                      visual_top_k=5120, visual_top_p=1.0, visual_temperature=1.0),
    "scene_edit": dict(guidance_scale=3.0, max_new_tokens=12800, text_top_k=200, text_top_p=0.5, text_temperature=0.7,
                       visual_top_k=5120, visual_top_p=1.0, visual_temperature=1.0),
}
SAMPLING_DEFAULTS["x2i"] = dict(SAMPLING_DEFAULTS["t2i"])

# ScanAR checkpoints were evaluated with constant CFG 3.0 and temperature 0.7 for every token.
SCANAR_SAMPLING = dict(guidance_scale=3.0, text_top_k=5120, text_top_p=1.0, text_temperature=0.7,
                       visual_top_k=5120, visual_top_p=1.0, visual_temperature=0.7)

INPUT_IMAGE_AREA = 512 * 512  # pixels; input views are resized to about this area (sides multiple of 16)


# ------------------------------------------------------------------------- t2i / x2i
T2I_SYSTEM_PROMPT = "You are a helpful assistant for t2i task."
X2I_SYSTEM_PROMPT = "You are a helpful assistant for x2i task."
ASPECT_RATIOS = {"1:1": (1, 1), "4:3": (4, 3), "3:4": (3, 4), "16:9": (16, 9), "9:16": (9, 16),
                 "3:2": (3, 2), "2:3": (2, 3), "21:9": (21, 9)}


def t2i_grid(aspect_ratio: str = "1:1", image_area: int = 1024 * 1024) -> tuple[int, int]:
    """Output token grid (height, width) for an aspect ratio; sides rounded down as in Emu3.5."""
    rw, rh = ASPECT_RATIOS[aspect_ratio]
    cells = image_area / 256
    return int((cells * rh / rw) ** 0.5), int((cells * rw / rh) ** 0.5)


def t2i(text: str, aspect_ratio: Optional[str] = "1:1", image_area: int = 1024 * 1024) -> TaskPrompt:
    """``aspect_ratio=None`` lets the model choose the output size."""
    cond = f"{BOS}{T2I_SYSTEM_PROMPT} USER: {text} ASSISTANT: {BSS}"
    uncond = f"{BOS}{T2I_SYSTEM_PROMPT} USER:  ASSISTANT: {BSS}"
    size = t2i_grid(aspect_ratio, image_area) if aspect_ratio else None
    return TaskPrompt("t2i", cond, uncond, [], dict(SAMPLING_DEFAULTS["t2i"]), 1, size)


def x2i(text: str, images: Sequence) -> TaskPrompt:
    vis = VIS * len(images)
    cond = f"{BOS}{X2I_SYSTEM_PROMPT} USER: {text}{vis} ASSISTANT: {BSS}"
    uncond = f"{BOS}{X2I_SYSTEM_PROMPT} USER: {vis} ASSISTANT: {BSS}"
    return TaskPrompt("x2i", cond, uncond, list(images), dict(SAMPLING_DEFAULTS["x2i"]), 1)


# ------------------------------------------------------------------------- scene_gen
SCENE_GEN_SYSTEM_PROMPT = (
    "You are an advanced controllable image generation model specialized in "
    "synthesizing high-quality robotic vision data. You will receive a scene "
    "description of the robot workspace and the robot proprioception at a "
    "target timestep. Your task is to generate the high-quality observation at "
    "the specified target timestep containing 3 views. Multi-View Consistency: High."
)
SCENE_GEN_VIEWS = ("head", "left_wrist", "right_wrist")
ARM_TYPES = ("AgiBot G1", "AgiBot G2", "ARX Robot", "AgileX Aloha")
_ARM_ALIASES = {"agibot g1": "AgiBot G1", "g1": "AgiBot G1", "agibot g2": "AgiBot G2", "g2": "AgiBot G2",
                "arx robot": "ARX Robot", "arx": "ARX Robot", "agilex aloha": "AgileX Aloha", "aloha": "AgileX Aloha"}
PROPRIO_KEYS = tuple(f"{s}_{n}" for s in ("left", "right") for n in ("ee_pos", "ee_quat_xyzw", "gripper_pos"))
_PROPRIO_SIZES = {"ee_pos": 3, "ee_quat_xyzw": 4, "gripper_pos": 1}
_POSITIVE_W_ARMS = {"ARX Robot", "AgileX Aloha"}
SCENE_FORMAT = re.compile(r"^Workspace: .+\nObjects: .+\nLighting: .+\nBackground: .+$", re.DOTALL)
_SPECIAL_TOKEN = re.compile(r"<\|[^|>]*\|>")


def normalize_arm_type(value: str) -> str:
    key = " ".join(str(value or "").split()).lower()
    if key not in _ARM_ALIASES:
        raise ValueError(f"robot arm type must be one of {list(ARM_TYPES)} (or g1/g2/arx/aloha), got {value!r}")
    return _ARM_ALIASES[key]


@lru_cache(maxsize=None)
def _data(name: str) -> dict:
    return json.loads(resources.files("xr_u1.data").joinpath(name).read_text(encoding="utf-8"))


def _quat_sign(arm: str, side: str, q: list[float]) -> list[float]:
    """Write q or -q the way the training data writes this arm's quaternions."""
    if arm in _POSITIVE_W_ARMS:
        return [-v for v in q] if q[3] < 0 else q
    refs = _data("quat_sign_refs.json")["arm_types"].get(arm, {}).get(side)
    if not refs:
        return q
    dot = lambda r: sum(a * b for a, b in zip(r, q))  # noqa: E731
    return [-v for v in q] if dot(max(refs, key=lambda r: abs(dot(r)))) < 0 else q


def normalize_proprio(proprio: Mapping[str, Any], arm_type: str) -> dict[str, list[float]]:
    """Check the six keys and unit quaternions, apply the sign rule, round to 3 decimals."""
    arm = normalize_arm_type(arm_type)
    if set(proprio) != set(PROPRIO_KEYS):
        raise ValueError(f"proprio must have exactly the keys {list(PROPRIO_KEYS)}, got {sorted(proprio)}")
    out = {}
    for key in PROPRIO_KEYS:
        raw = proprio[key]
        vals = [float(v) for v in (raw if isinstance(raw, (list, tuple)) else [raw])]
        side, kind = key.split("_", 1)
        if len(vals) != _PROPRIO_SIZES[kind] or not all(math.isfinite(v) for v in vals):
            raise ValueError(f"proprio.{key} must contain {_PROPRIO_SIZES[kind]} finite number(s)")
        if kind == "ee_quat_xyzw":
            norm = math.sqrt(sum(v * v for v in vals))
            if abs(norm - 1.0) > 0.01:
                raise ValueError(f"proprio.{key} must be a unit quaternion [x, y, z, w], norm is {norm:.4f}")
            vals = _quat_sign(arm, side, vals)
        out[key] = [(round(v, 3) or 0.0) for v in vals]  # never write -0.0
    return out


def format_proprio(proprio: Mapping[str, Sequence[float]]) -> str:
    return json.dumps({k: list(proprio[k]) for k in PROPRIO_KEYS}, separators=(",", ":"))


def default_poses(arm_type: str) -> list[tuple[str, dict[str, list[float]]]]:
    arm = normalize_arm_type(arm_type)
    return [(p["id"], normalize_proprio(p["proprio"], arm)) for p in _data("default_poses.json")["arm_types"].get(arm, [])]


def check_scene_description(text: str) -> str:
    text = text.strip()
    for marker in ("Current Robot Proprioception:", "Scene Description:", "Robot Arm Type:"):
        if marker in text:
            raise ValueError(f"scene description must not contain {marker!r}")
    if not text or _SPECIAL_TOKEN.search(text):
        raise ValueError("scene description must be non-empty and contain no special tokens")
    return text


def scene_gen(arm_type: str, scene: str, proprio: Optional[Mapping[str, Any]] = None,
              rng: Optional[random.Random] = None) -> TaskPrompt:
    """``scene`` should use the 4-line training layout (``Workspace:``/``Objects:``/``Lighting:``/``Background:``).

    Without ``proprio`` a default initial pose of the arm is picked at random.
    """
    arm = normalize_arm_type(arm_type)
    if proprio is None:
        proprio = (rng or random).choice(default_poses(arm))[1]
    else:
        proprio = normalize_proprio(proprio, arm)
    cond, uncond = scene_gen_strings(arm, check_scene_description(scene), format_proprio(proprio))
    return TaskPrompt("scene_gen", cond, uncond, [], dict(SAMPLING_DEFAULTS["scene_gen"]), 3)


def scene_gen_strings(arm: str, scene: str, proprio_json: str) -> tuple[str, str]:
    """(cond, uncond) for already normalized inputs."""
    cond = (f"{BOS}{SCENE_GEN_SYSTEM_PROMPT} Robot Arm Type: {arm}. Scene Description: {scene} "
            f"Current Robot Proprioception: {proprio_json}. {BSS}")
    uncond = f"{BOS}{SCENE_GEN_SYSTEM_PROMPT} Robot Arm Type: {arm}. {BSS}"
    return cond, uncond


# ------------------------------------------------------------------------- scene_edit
SCENE_EDIT_SYSTEM_PROMPT = (
    "You are a powerful scene editing model. You will receive an editing "
    "instruction and a sequence of multi-view images from the same scene. "
    "Apply the instruction to the specified elements consistently across all "
    "views. Keep everything not mentioned in the instruction unchanged. Do "
    "not add, remove, or modify any other elements. Preserve the original "
    "viewpoint, composition, style, lighting, and temporal continuity unless "
    "instructed otherwise."
)
# One fixed sentence form per edit type, as in the training data.
EDIT_SENTENCE_FORMS = {
    "replace": re.compile(r"^Replace the \S.* with \S.*\.$"),
    "transfer": re.compile(r"^Change the \S.* of the \S.* to \S.*, keeping its shape, size and position as in the input\.$"),
    "lighting": re.compile(r"^Change the lighting to \S.*\.$"),
    "add": re.compile(r"^Add (a|an|the|\d+|some|two|three) \S.*\.$"),
    "remove": re.compile(r"^Remove the \S.*\.$"),
    "move": re.compile(r"^Move the \S.* (\d+ cm (left|right|forward|backward)|\d+ degrees (clockwise|counterclockwise))\.$"),
}
MAX_EDITS = 4


def edit_type(sentence: str) -> Optional[str]:
    return next((k for k, pat in EDIT_SENTENCE_FORMS.items() if pat.match(sentence)), None)


def join_edits(sentences: Sequence[str]) -> str:
    """Compound edits on one line: drop each final period, join with '. ', end with '.'."""
    parts = [" ".join(s.split()).rstrip(".") for s in sentences]
    if not parts or not all(parts):
        raise ValueError("empty edit sentence")
    return ". ".join(parts) + "."


def multi_view_consistency(instruction: str) -> str:
    """Training packing rule: High for lighting edits, otherwise Low (first edit decides)."""
    return "High" if instruction.lstrip().startswith("Change the lighting") else "Low"


def scene_edit(instruction: str | Sequence[str], images: Sequence) -> TaskPrompt:
    if not 1 <= len(images) <= 8:
        raise ValueError("scene_edit takes 1 to 8 views")
    # As in training, every view is resized to the size of the first one, so all input (and output)
    # views share one token grid.
    first = images[0]
    if hasattr(first, "resize") and any(hasattr(im, "size") and im.size != first.size for im in images[1:]):
        from PIL import Image

        images = [im if im.size == first.size else im.resize(first.size, Image.BICUBIC) for im in images]
    if not isinstance(instruction, str):
        instruction = join_edits(instruction)
    instruction = " ".join(instruction.split())
    if not instruction or "Edit Instruction:" in instruction or _SPECIAL_TOKEN.search(instruction):
        raise ValueError("edit instruction must be non-empty and contain no 'Edit Instruction:' or special tokens")
    system = f"{SCENE_EDIT_SYSTEM_PROMPT} Multi-View Consistency: {multi_view_consistency(instruction)}."
    vis = VIS * len(images)
    cond = f"{BOS}{system} Edit Instruction: {instruction} {vis}{BSS}"
    uncond = f"{BOS}{system}{vis}{BSS}"
    return TaskPrompt("scene_edit", cond, uncond, list(images), dict(SAMPLING_DEFAULTS["scene_edit"]), len(images))


TASKS = {"t2i": t2i, "x2i": x2i, "scene_gen": scene_gen, "scene_edit": scene_edit}
