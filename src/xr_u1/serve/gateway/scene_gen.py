"""scene_gen inputs: robot arm type, proprioception and the scene description.

Formats follow the scene-generation benchmark ``text_prompt`` :

* proprio: compact JSON with six keys, three decimals, ``-0.0`` written as ``0.0`` (see xr_u1.prompts);
* scene: four lines ``Workspace: ...`` / ``Objects: ...`` / ``Lighting: ...`` / ``Background: ...``.
"""

from __future__ import annotations

import random
import re
from typing import Any, Mapping

from xr_u1 import prompts

from .errors import RequestError
from .vlm_client import VLMClient, extract_json, has_cjk

ARM_TYPES = prompts.ARM_TYPES
SCENE_CATEGORIES = ("workspace", "objects", "lighting", "background")
_SCENE_LABELS = {"workspace": "Workspace", "objects": "Objects", "lighting": "Lighting", "background": "Background"}
_SPECIAL_TOKEN_RE = re.compile(r"<\|[^|>]*\|>")
_FORBIDDEN_MARKERS = ("Current Robot Proprioception:", "Scene Description:", "Robot Arm Type:")
ROBOT_SLUGS = {"AgiBot G1": "agibot_g1", "AgiBot G2": "agibot_g2", "ARX Robot": "arx_robot",
               "AgileX Aloha": "agilex_aloha"}
format_proprio = prompts.format_proprio


def normalize_arm_type(value: str | None) -> str:
    try:
        return prompts.normalize_arm_type(value or "")
    except ValueError as exc:
        raise RequestError(str(exc)) from exc


def normalize_proprio(proprio: Mapping[str, Any], arm_type: str) -> dict[str, list[float]]:
    if not isinstance(proprio, Mapping):
        raise RequestError("proprio must be a JSON object")
    try:
        return prompts.normalize_proprio(proprio, arm_type)
    except (ValueError, TypeError) as exc:
        raise RequestError(str(exc)) from exc


def default_poses(arm_type: str) -> list[tuple[str, dict[str, list[float]]]]:
    return prompts.default_poses(arm_type)


def default_pose(arm_type: str, rng: random.Random | None = None) -> tuple[str, dict[str, list[float]]]:
    """Pick one confirmed initial pose of this arm at random; returns (pose_id, proprio)."""
    poses = default_poses(arm_type)
    if not poses:
        raise RequestError(f"no default pose for {arm_type}; pass proprio explicitly")
    return (rng or random).choice(poses)


# ---------------------------------------------------------------- scene description
def check_scene_text(text: str) -> str:
    text = text.strip()
    if not text:
        raise RequestError("scene description (instruction) is empty")
    for marker in _FORBIDDEN_MARKERS:
        if marker in text:
            raise RequestError(f"scene description must not contain {marker!r}")
    if _SPECIAL_TOKEN_RE.search(text):
        raise RequestError("scene description must not contain special tokens such as <|...|>")
    return text


def is_structured_scene(text: str) -> bool:
    """True for the training layout: four lines Workspace/Objects/Lighting/Background, English only."""
    return bool(prompts.SCENE_FORMAT.match(text.strip())) and not has_cjk(text)


def scene_text_from_json(data: Any) -> str | None:
    if not isinstance(data, Mapping):
        return None
    lines = []
    for key in SCENE_CATEGORIES:
        value = data.get(key)
        if isinstance(value, Mapping):
            value = value.get("description")
        if not isinstance(value, str) or not value.strip():
            return None
        lines.append(f"{_SCENE_LABELS[key]}: {' '.join(value.split())}")
    return "\n".join(lines)


def scene_expansion_prompt(user_text: str) -> str:
    """Brief text -> four-category scene description (rules of scene_generation/prompts.py)."""
    return f"""You are an expert at describing indoor robot manipulation scenes for image generation.

The user provided a scene description:
"{user_text}"

### Task
Rewrite it into a detailed, structured English scene description with four semantic categories.
Keep everything the user specified (workspace, objects, lighting, background, colors, materials, positions).
Invent realistic visual details only for what the user did not mention.
If the user text is not in English, translate it.

### Required Semantic Categories
1. **Workspace** — 1 to 2 short sentences. The surface or area for manipulation
   (e.g., table, desk, countertop, shelf, tray, stovetop, cabinet).
   Must include: category, visual details, texture, and color.
2. **Objects** — 4 to 6 short sentences. Each sentence introduces ONE different real object on or near the workspace.
   Must include: exact name, color, material, texture, shape, and position relative to the workspace.
   Do not spend a sentence on shadows, reflections or on an object already described.
   If the user named fewer than 4 objects, keep all of them and add everyday objects that fit the scene
   until there are at least 4 different objects.
   Use spatial terms: left edge, center, far corner, near side, behind, in front of.
3. **Lighting** — 1 to 2 short sentences. Light source type, color temperature, intensity, direction,
   and any visible shadows or reflections. Lighting must be consistent with the background.
4. **Background** — 3 to 6 short sentences. Distant scene elements: walls, floors, distant furniture,
   windows, outdoor views. Do NOT include objects that are on the workspace.

### Rules
- Do NOT describe or mention the robot arm, gripper, or any robot hardware.
- The specific category name of the workspace (e.g., "table", "desk") MUST appear ONLY in the "workspace"
  field. In all other categories refer to it ONLY as "workspace".
- Use short descriptive sentences, one visual element per sentence, concrete visual terms.
- Do NOT use subjective words (beautiful, elegant, cozy) and do not describe mood or actions.

### Output Format
Return valid JSON only:
```json
{{"workspace": "...", "objects": "...", "lighting": "...", "background": "..."}}
```"""


def expand_scene(vlm: VLMClient, user_text: str) -> str | None:
    reply = vlm.chat([{"role": "user", "content": scene_expansion_prompt(user_text)}], max_tokens=2048)
    text = scene_text_from_json(extract_json(reply))
    if text is None:
        return None
    try:
        return check_scene_text(text)
    except RequestError:
        return None
