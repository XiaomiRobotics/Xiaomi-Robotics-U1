"""Task prompts must match real training / benchmark rows character for character."""
import json
import re
from pathlib import Path

import pytest

from xr_u1 import prompts
from xr_u1.tokens import BOS, BSS, VIS_PLACEHOLDER as VIS

FIXTURES = json.loads((Path(__file__).parent / "fixtures" / "training_prompts.json").read_text(encoding="utf-8"))


def pack_mvc(text_prompt: str) -> str:
    """Training packer: insert 'Multi-View Consistency: L.' before 'Edit Instruction:'."""
    i = text_prompt.find("Edit Instruction:")
    instruction = text_prompt[i + len("Edit Instruction:"):].lstrip()
    level = "High" if instruction.startswith("Change the lighting") else "Low"
    return f"{text_prompt[:i].rstrip()} Multi-View Consistency: {level}. {text_prompt[i:].lstrip()}"


@pytest.mark.parametrize("row", FIXTURES["scene_edit"])
def test_scene_edit_matches_training(row):
    packed = pack_mvc(row["text_prompt"])
    instruction = row["text_prompt"].split("Edit Instruction: ", 1)[1].split(VIS)[0].strip()
    n = row["text_prompt"].split(BSS)[0].count(VIS)
    p = prompts.scene_edit(instruction, [None] * n)
    assert p.prompt == BOS + packed.split(BSS)[0] + BSS
    system = re.match(r"(.*?)\s*Edit Instruction:", packed, re.DOTALL).group(1).strip()
    assert p.uncond_prompt == BOS + system + VIS * n + BSS


@pytest.mark.parametrize("row", FIXTURES["scene_gen"])
def test_scene_gen_matches_benchmark(row):
    text = row["text_prompt"].split(BSS)[0]
    arm = re.search(r"Robot Arm Type: ([^.]*)\.", text).group(1)
    scene = re.search(r"Scene Description: (.*) Current Robot Proprioception:", text, re.DOTALL).group(1)
    proprio = json.loads(re.search(r"Current Robot Proprioception: (\{.*\})\.", text).group(1))
    p = prompts.scene_gen(arm, scene, proprio)
    assert p.prompt == BOS + text + BSS
    assert p.uncond_prompt == f"{BOS}{prompts.SCENE_GEN_SYSTEM_PROMPT} Robot Arm Type: {arm}. {BSS}"


def test_proprio_format():
    pose = {"left_ee_pos": [0.3451, -0.0001, 0.039], "left_ee_quat_xyzw": [0.0, 0.0, 0.0, -1.0], "left_gripper_pos": 35.2,
            "right_ee_pos": [0.345, -0.302, 0.039], "right_ee_quat_xyzw": [0.0, 0.0, 0.0, 1.0], "right_gripper_pos": [35.28]}
    out = prompts.format_proprio(prompts.normalize_proprio(pose, "aloha"))
    assert out == ('{"left_ee_pos":[0.345,0.0,0.039],"left_ee_quat_xyzw":[0.0,0.0,0.0,1.0],"left_gripper_pos":[35.2],'
                   '"right_ee_pos":[0.345,-0.302,0.039],"right_ee_quat_xyzw":[0.0,0.0,0.0,1.0],"right_gripper_pos":[35.28]}')


def test_default_poses_and_edits():
    for arm in prompts.ARM_TYPES:
        assert prompts.default_poses(arm)
    assert prompts.join_edits(["Change the lighting to cold blue moonlight.", "Add a yellow duck on the table."]) == \
        "Change the lighting to cold blue moonlight. Add a yellow duck on the table."
    assert prompts.edit_type("Remove the red cup.") == "remove"
    assert prompts.t2i_grid("4:3") == (55, 73)
