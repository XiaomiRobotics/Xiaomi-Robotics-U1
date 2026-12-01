"""vLLM-side helpers that do not need a GPU or vLLM installed."""
import pytest

from xr_u1.processing import EncodedPrompt
from xr_u1.vllm import patch


def test_patch_set_targets():
    targets = [t for _, t in patch.patches()]
    assert len(targets) == len(set(targets)) >= 15
    assert "v1/core/sched/batch_scheduler.py" in targets and "v1/worker/xr_u1_scanar.py" in targets
    assert all(not t.startswith("model_executor/models/") for t in targets)  # stock Qwen3 model


def test_position_shift():
    from xr_u1.vllm.engine import _position_shift

    assert _position_shift(EncodedPrompt([1, 2, 3])) is None
    assert _position_shift(EncodedPrompt([1, 2, 3, 4], [0, 1, 7, 8])) == [(2, 5)]
    # two gaps (x2i: instruction dropped, then the text between the image and the answer)
    assert _position_shift(EncodedPrompt([1, 2, 3, 4, 5], [0, 1, 7, 8, 12])) == [(2, 5), (4, 8)]
    with pytest.raises(ValueError):
        _position_shift(EncodedPrompt([1, 2, 3], [0, 2, 2]))


def test_position_shift_matches_instruction_free_prompt():
    """Every task's ScanAR uncond prompt is representable, and the piecewise rule reproduces it."""
    import numpy as np
    from PIL import Image

    from xr_u1 import prompts
    from xr_u1.processing import U1Processor
    from xr_u1.vllm.engine import _position_shift

    import re

    from xr_u1 import tokens

    special = {tokens.BOS: tokens.IDS.bos, tokens.BSS: tokens.IDS.bss}

    def encode_text(text):  # one id per character, real ids for the special tokens
        return [i for part in re.split(r"(<\|[^|>]*\|>)", text) if part
                for i in ([special[part]] if part in special else [ord(c) for c in part])]

    proc = U1Processor(None, None)
    proc.encode_text = encode_text
    proc.header_ids = lambda h, w: [tokens.IDS.boi] + encode_text(f"{h}*{w}") + [tokens.IDS.img]
    grid = __import__("torch").zeros(2, 3, dtype=__import__("torch").long)
    proc.encode_image = lambda image, **kw: grid
    img = Image.new("RGB", (32, 32))
    for task in (prompts.t2i("a cat"), prompts.x2i("make it red", [img]),
                 prompts.scene_edit("Remove the red cup.", [img, img]),
                 prompts.scene_gen("g1", "Workspace: a.\nObjects: b.\nLighting: c.\nBackground: d.")):
        cond = proc.encode(task.prompt, task.images)
        uncond = proc.instruction_free_prompt(cond)
        segs = _position_shift(uncond)
        idx = np.arange(len(uncond))
        cuts = np.array([c for c, _ in segs or []], dtype=np.int64)
        shifts = np.array([d for _, d in segs or []], dtype=np.int64)
        k = np.searchsorted(cuts, idx, side="right") - 1
        got = idx + np.where(k >= 0, shifts[np.maximum(k, 0)] if len(shifts) else 0, 0)
        assert got.tolist() == uncond.positions(), task.task
