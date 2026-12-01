"""scene_edit instruction rewriting into the training sentence forms.

Training data (jun/transfer_data_process multiview edit JSONLs) uses one
fixed sentence form per edit type:

    replace   Replace the <source> with <target>.
    transfer  Change the <surface aspects> of the <source> to <new appearance>,
              keeping its shape, size and position as in the input.
    lighting  Change the lighting to <target>.
    add       Add <target> on/near <specific scene reference>.
    remove    Remove the <source>.
    move      Move the <source> <N> cm left|right|forward|backward.
              Move the <source> <N> degrees clockwise|counterclockwise.   (simulation data)

Compound instructions (2-4 edits) are written on one line: every sentence
without its final period, joined with ". ", plus a final "." — the
``single_line_period_separated_v1`` format of export_compound_rl_jsonl.py.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any

from PIL import Image

from .errors import RequestError
from .images import vlm_image_url
from .vlm_client import VLMClient, extract_json

logger = logging.getLogger("xr_u1.gateway.scene_edit")

MAX_EDITS = 4
SENTENCE_PATTERNS = {
    "replace": re.compile(r"^Replace the \S.* with \S.*\.$"),
    "transfer": re.compile(r"^Change the \S.* of the \S.* to \S.*, keeping its shape, size and position as in the input\.$"),
    "lighting": re.compile(r"^Change the lighting to \S.*\.$"),
    "add": re.compile(r"^Add (a|an|the|\d+|some|two|three) \S.*\.$"),
    "remove": re.compile(r"^Remove the \S.*\.$"),
    "move": re.compile(r"^Move the \S.* (\d+ cm (left|right|forward|backward)|\d+ degrees (clockwise|counterclockwise))\.$"),
}
_SPECIAL_TOKEN_RE = re.compile(r"<\|[^|>]*\|>")


def check_instruction_text(text: str) -> str:
    text = " ".join(str(text).split())
    if not text:
        raise RequestError("edit instruction is empty")
    if "Edit Instruction:" in text or _SPECIAL_TOKEN_RE.search(text):
        raise RequestError("edit instruction must not contain 'Edit Instruction:' or special tokens such as <|...|>")
    return text


def join_instructions(sentences: list[str]) -> str:
    """single_line_period_separated_v1: strip each final period, join with '. ', end with '.'."""
    parts = [" ".join(s.split()).rstrip(".") for s in sentences]
    if not parts or any(not p for p in parts):
        raise ValueError("empty edit sentence")
    return ". ".join(parts) + "."


def validate_edits(data: Any) -> tuple[list[dict[str, str]], list[str]]:
    """Return (edits, problems). ``edits`` is usable only when ``problems`` is empty."""
    problems: list[str] = []
    if not isinstance(data, dict) or not isinstance(data.get("edits"), list):
        return [], ['the reply must be a JSON object {"edits": [...]}']
    edits = []
    for i, item in enumerate(data["edits"], 1):
        if not isinstance(item, dict):
            problems.append(f"edit {i} is not an object")
            continue
        kind = str(item.get("type", "")).strip().lower()
        sentence = " ".join(str(item.get("sentence", "")).split())
        if kind not in SENTENCE_PATTERNS:
            problems.append(f"edit {i}: unknown type {kind!r}")
            continue
        if not sentence.endswith("."):
            sentence += "."
        if _SPECIAL_TOKEN_RE.search(sentence) or "Edit Instruction:" in sentence:
            problems.append(f"edit {i}: sentence contains control tokens")
        elif not SENTENCE_PATTERNS[kind].match(sentence):
            problems.append(f"edit {i} ({kind}): sentence does not follow the required form: {sentence!r}")
        elif sentence[:-1].count(". ") > 0:
            problems.append(f"edit {i}: one edit must be a single sentence: {sentence!r}")
        edits.append({"type": kind, "sentence": sentence})
    if not edits and not problems:
        problems.append(f"no edits returned{': ' + str(data.get('reason')) if data.get('reason') else ''}")
    if len(edits) > MAX_EDITS:
        problems.append(f"at most {MAX_EDITS} edits are allowed, got {len(edits)}")
    if sum(e["type"] == "lighting" for e in edits) > 1:
        problems.append("at most one lighting edit is allowed")
    return edits, problems


def rewrite_prompt(user_text: str, view_names: list[str]) -> str:
    views = ", ".join(view_names)
    return f"""You rewrite scene editing instructions for a multi-view image editing model.
You will receive {len(view_names)} labeled images of the SAME robot manipulation scene ({views}) and the user's instruction.

User instruction:
"{user_text}"

### Task
Split the instruction into atomic edits, in the user's order, and rewrite each edit as ONE English sentence
using EXACTLY one of the forms below. Translate non-English input.

| type | required sentence form |
| --- | --- |
| replace | Replace the <source> with <target>. |
| transfer | Change the <surface aspects> of the <source> to <new appearance>, keeping its shape, size and position as in the input. |
| lighting | Change the lighting to <new illumination>. |
| add | Add <a/an target object> on/near <specific existing support or object>. |
| remove | Remove the <source>. |
| move | Move the <source> <N> cm left/right/forward/backward.  or  Move the <source> <N> degrees clockwise/counterclockwise. |

### Rules
- Keep the user's intent exactly: the same objects, targets, appearances, positions and amounts.
  Do NOT add edits, objects or details the user did not ask for. Add only minimal visible attributes
  (color, material, shape) needed to identify a source object unambiguously in the images.
- replace changes an object's type or shape; transfer changes only surface appearance (color, material,
  texture, pattern, finish) and keeps the geometry. A pure color/material change is transfer.
- Identify every source by its intrinsic properties (type, color, material, shape, markings) as seen in the
  images. Never refer to camera views or image names. Locations must be scene references
  (e.g. "on the left side of the wooden table", "next to the red cup").
- Name the real support and location for add. Never use "there", "to the scene" or "supported by".
- lighting describes only the new illumination (color, color temperature, brightness, quality), at most once.
- At most {MAX_EDITS} edits. Different edits must act on different objects and be applicable independently to
  the original scene; never edit an object added by another edit.
- Never modify the robot or its hardware.
- If no part of the instruction can be expressed with these forms, return {{"edits": [], "reason": "..."}}.

### Output
Return valid JSON only:
```json
{{"edits": [{{"type": "replace", "sentence": "Replace the red ceramic mug with a blue glass bottle."}}]}}
```"""


@dataclass
class RewriteResult:
    instruction: str
    edits: list[dict[str, str]] = field(default_factory=list)
    rewritten: bool = False
    problems: list[str] = field(default_factory=list)


def rewrite_instruction(vlm: VLMClient, user_text: str, images: list[Image.Image],
                        view_names: list[str], max_attempts: int = 2) -> RewriteResult:
    """VLM rewrite + local validation; one retry with the validation errors, else fall back to the input."""
    content: list[dict[str, Any]] = [{"type": "text", "text": rewrite_prompt(user_text, view_names)}]
    for name, img in zip(view_names, images):
        content.append({"type": "text", "text": f"### View: {name}"})
        content.append({"type": "image_url", "image_url": {"url": vlm_image_url(img)}})
    messages: list[dict[str, Any]] = [{"role": "user", "content": content}]
    problems: list[str] = []
    for attempt in range(1, max_attempts + 1):
        reply = vlm.chat(messages, max_tokens=2048)
        if reply is None:
            problems = ["VLM unavailable"]
            break
        edits, problems = validate_edits(extract_json(reply))
        if not problems:
            return RewriteResult(join_instructions([e["sentence"] for e in edits]), edits, True)
        logger.warning("edit rewrite attempt %d rejected: %s", attempt, problems)
        messages = messages + [
            {"role": "assistant", "content": reply},
            {"role": "user", "content": "Your answer was rejected:\n- " + "\n- ".join(problems)
             + "\nFix these problems and return the complete JSON again."},
        ]
    return RewriteResult(check_instruction_text(user_text), [], False, problems)
