"""Per-task pipelines: prompt preparation -> model backend request -> post-processing."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any

from PIL import Image

from . import scene_edit, scene_gen, templates
from .config import settings
from .backend_client import BackendClient, BackendResult
from .enhance import enhance_t2i, enhance_x2i
from .errors import BackendError, RequestError
from .images import smart_resize, target_size, to_base64_png
from .vlm_client import VLMClient

logger = logging.getLogger("xr_u1.gateway.pipeline")

TASK_TYPES = ("t2i", "x2i", "scene_gen", "scene_edit")
EDIT_VIEW_NAMES_3 = ["ego", "wrist_left", "wrist_right"]


@dataclass
class TaskInput:
    task_type: str
    instruction: str
    images: list[Image.Image] = field(default_factory=list)
    robot_arm_type: str | None = None
    proprio: dict[str, Any] | None = None
    enhance_prompt: bool = True
    aspect_ratio: str = "auto"
    image_area: int | None = None
    sampling: dict[str, Any] = field(default_factory=dict)


@dataclass
class PromptResult:
    """The instruction after the optional VLM rewrite (``instruction`` is what the model receives)."""
    input_instruction: str
    instruction: str
    enhanced: bool
    seconds: float = 0.0
    info: dict[str, Any] = field(default_factory=dict)  # task-specific: edits, rewrite_problems, ...


@dataclass
class TaskOutput:
    images: list[Image.Image]
    prompt_info: dict[str, Any]
    usage: dict[str, Any]
    attempts: int
    view_names: list[str] | None = None
    timings: dict[str, float] = field(default_factory=dict)


class Pipeline:
    def __init__(self, backend: BackendClient | None = None, vlm: VLMClient | None = None) -> None:
        self.backend = backend or BackendClient()
        self.vlm = vlm or VLMClient()

    # ------------------------------------------------------------ dispatch
    def run(self, task: TaskInput) -> TaskOutput:
        handler = {"t2i": self._t2i, "x2i": self._x2i, "scene_gen": self._scene_gen,
                   "scene_edit": self._scene_edit}.get(task.task_type)
        if handler is None:
            raise RequestError(f"task_type must be one of {list(TASK_TYPES)}")
        if task.task_type != "t2i" and (task.aspect_ratio != "auto" or task.image_area is not None):
            raise RequestError("aspect_ratio/image_area are only supported for t2i")
        return handler(task)

    # ------------------------------------------------------------ prompt rewriting
    def enhance(self, task: TaskInput) -> PromptResult:
        """Validate the instruction and, if ``task.enhance_prompt`` and a VLM is configured, rewrite it.

        Used by every task before generation and exposed on its own as ``POST /api/enhance``; the VLM is
        never required: without it (or when it fails) the input instruction is returned unchanged.
        """
        t0 = time.time()
        use_vlm = task.enhance_prompt and self.vlm.enabled
        kind = task.task_type
        info: dict[str, Any] = {}
        if kind == "t2i":
            text = _require_text(task.instruction)
            out = enhance_t2i(self.vlm, text) if use_vlm else None
        elif kind == "x2i":
            text = _require_text(task.instruction)
            out = enhance_x2i(self.vlm, text, task.images) if use_vlm else None
        elif kind == "scene_gen":
            text = scene_gen.check_scene_text(task.instruction or "")
            structured = scene_gen.is_structured_scene(text)
            out = scene_gen.expand_scene(self.vlm, text) if (use_vlm and not structured) else None
            if use_vlm and not structured and out is None:
                logger.warning("scene description expansion failed; using the input text")
            info["input_was_structured"] = structured
        elif kind == "scene_edit":
            text = scene_edit.check_instruction_text(task.instruction or "")
            if use_vlm:
                if not task.images:
                    raise RequestError("scene_edit rewriting needs the input views")
                rewrite = scene_edit.rewrite_instruction(self.vlm, text, task.images, edit_view_names(len(task.images)))
                if not rewrite.rewritten:
                    logger.warning("edit rewrite failed (%s); using the input text", rewrite.problems)
            else:
                rewrite = scene_edit.RewriteResult(text)
            out = rewrite.instruction if rewrite.rewritten else None
            info.update(edits=rewrite.edits, rewrite_problems=rewrite.problems)
        else:
            raise RequestError(f"task_type must be one of {list(TASK_TYPES)}")
        return PromptResult(text, out or text, out is not None, round(time.time() - t0, 2), info)

    def _generate(self, task_type: str, cond: str, uncond: str, images_b64: list[str],
                  sampling_override: dict[str, Any], expected_images: int | None) -> tuple[BackendResult, int]:
        """Call the backend; resend when the image count is wrong."""
        sampling = {**templates.DEFAULT_SAMPLING[task_type], **sampling_override}
        attempts = max(1, settings.backend_max_attempts)
        result = None
        for attempt in range(1, attempts + 1):
            if attempt > 1 and sampling.get("seed") is not None:  # a fixed seed would repeat the bad sample
                sampling = {**sampling, "seed": sampling["seed"] + 1}
            result = self.backend.complete(cond, uncond, images_b64, sampling)
            count = len(result.images)
            if count and (expected_images is None or count == expected_images):
                return result, attempt
            logger.warning("%s attempt %d/%d: got %d image(s), expected %s (finish_reason=%s)",
                           task_type, attempt, attempts, count, expected_images or ">=1", result.finish_reason)
        raise BackendError(f"backend returned {len(result.images)} image(s) after {attempts} attempt(s), "
                           f"expected {expected_images or 'at least 1'}")

    # ------------------------------------------------------------ t2i
    def _t2i(self, task: TaskInput) -> TaskOutput:
        if task.images:
            raise RequestError("t2i does not accept input images")
        grid = _t2i_grid(task.aspect_ratio, task.image_area)
        size = (grid[0] * templates.SIZE_MULTIPLE, grid[1] * templates.SIZE_MULTIPLE) if grid else None
        pr = self.enhance(task)
        prompt_text = pr.instruction
        t1 = time.time()
        cond, uncond = templates.t2i_prompts(prompt_text)
        size_fields = templates.t2i_size_fields(*grid) if grid else {}
        result, attempts = self._generate("t2i", cond, uncond, [], {**task.sampling, **size_fields}, None)
        info = {
            **_prompt_info(pr), "prompt": cond, "uncond_prompt": uncond,
            "aspect_ratio": task.aspect_ratio,
            "image_area": (task.image_area or templates.DEFAULT_IMAGE_AREA) if grid else None,
            "requested_size": list(size) if size else None,
        }
        if size and any(img.size != size for img in result.images):
            # The backend ignored the forced resolution (seen when its vLLM patches are incomplete).
            info["size_mismatch"] = True
            logger.warning("t2i: requested %dx%d, backend returned %s", *size, [img.size for img in result.images])
        return TaskOutput(result.images, info, result.usage, attempts, timings=_timings(pr, t1))

    # ------------------------------------------------------------ x2i
    def _x2i(self, task: TaskInput) -> TaskOutput:
        if not task.images:
            raise RequestError("x2i needs at least one input image")
        pr = self.enhance(task)
        prompt_text = pr.instruction
        t1 = time.time()
        area = templates.IMAGE_AREA["x2i"]
        images_b64 = [to_base64_png(smart_resize(img, area)) for img in task.images]
        cond, uncond = templates.x2i_prompts(prompt_text, len(task.images))
        result, attempts = self._generate("x2i", cond, uncond, images_b64, task.sampling, None)
        original_size = task.images[0].size
        outputs = [img.resize(original_size, Image.BICUBIC) for img in result.images]
        return TaskOutput(outputs, {
            **_prompt_info(pr), "model_output_sizes": [list(i.size) for i in result.images],
            "prompt": cond, "uncond_prompt": uncond,
        }, result.usage, attempts, timings=_timings(pr, t1))

    # ------------------------------------------------------------ scene_gen
    def _scene_gen(self, task: TaskInput) -> TaskOutput:
        if task.images:
            raise RequestError("scene_gen does not accept input images")
        arm_type = scene_gen.normalize_arm_type(task.robot_arm_type)
        if task.proprio is None:
            pose_id, proprio = scene_gen.default_pose(arm_type)
        else:
            pose_id, proprio = None, scene_gen.normalize_proprio(task.proprio, arm_type)
        pr = self.enhance(task)
        scene_text = pr.instruction
        t1 = time.time()
        cond, uncond = templates.scene_gen_prompts(arm_type, scene_text, scene_gen.format_proprio(proprio))
        expected = len(templates.SCENE_GEN_VIEWS)
        result, attempts = self._generate("scene_gen", cond, uncond, [], task.sampling, expected)
        return TaskOutput(result.images, {
            **_prompt_info(pr), "robot_arm_type": arm_type, "proprio": proprio, "default_pose_id": pose_id,
            "prompt": cond, "uncond_prompt": uncond,
        }, result.usage, attempts, view_names=list(templates.SCENE_GEN_VIEWS), timings=_timings(pr, t1))

    # ------------------------------------------------------------ scene_edit
    def _scene_edit(self, task: TaskInput) -> TaskOutput:
        if not task.images:
            raise RequestError("scene_edit needs at least one input image (all views of one scene)")
        n = len(task.images)
        view_names = edit_view_names(n)
        pr = self.enhance(task)
        t1 = time.time()
        # All views are resized to the size derived from the first view (training hard_resize).
        size = target_size(task.images[0], templates.IMAGE_AREA["scene_edit"])
        images_b64 = [to_base64_png(img.resize(size, Image.BICUBIC)) for img in task.images]
        cond, uncond, level = templates.scene_edit_prompts(pr.instruction, n)
        result, attempts = self._generate("scene_edit", cond, uncond, images_b64, task.sampling, n)
        outputs = [out if out.size == src.size else out.resize(src.size, Image.LANCZOS)
                   for out, src in zip(result.images, task.images)]
        return TaskOutput(outputs, {
            **_prompt_info(pr), "multiview_consistency": level,
            "model_input_size": list(size), "model_output_sizes": [list(i.size) for i in result.images],
            "prompt": cond, "uncond_prompt": uncond,
        }, result.usage, attempts, view_names=view_names, timings=_timings(pr, t1))


def _require_text(text: str) -> str:
    text = (text or "").strip()
    if not text:
        raise RequestError("instruction is empty")
    if "<|" in text and "|>" in text:
        raise RequestError("instruction must not contain special tokens such as <|...|>")
    return text


def _t2i_grid(aspect_ratio: str, image_area: int | None) -> tuple[int, int] | None:
    """Token grid for a t2i request, or None when the model chooses the size ("auto")."""
    if aspect_ratio == "auto":
        return None  # image_area is not used: the model picks both the shape and the size
    if aspect_ratio not in templates.ASPECT_RATIOS:
        raise RequestError(f"aspect_ratio must be auto or one of {list(templates.ASPECT_RATIOS)}, got {aspect_ratio!r}")
    area = templates.DEFAULT_IMAGE_AREA if image_area is None else image_area
    if area not in templates.IMAGE_AREA_TIERS:
        raise RequestError(f"image_area must be one of {list(templates.IMAGE_AREA_TIERS)} (512x512 or 1024x1024), got {area}")
    return templates.t2i_grid(area, aspect_ratio)


def edit_view_names(n: int) -> list[str]:
    return EDIT_VIEW_NAMES_3 if n == 3 else [f"view_{i}" for i in range(n)]


def _prompt_info(pr: PromptResult) -> dict[str, Any]:
    return {"input_instruction": pr.input_instruction, "processed_instruction": pr.instruction,
            "enhanced": pr.enhanced, **pr.info}


def _timings(pr: PromptResult, t1: float) -> dict[str, float]:
    return {"prompt_sec": pr.seconds, "generate_sec": round(time.time() - t1, 2)}
