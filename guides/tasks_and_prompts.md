# Tasks and prompts

[`xr_u1/prompts.py`](../src/xr_u1/prompts.py) builds every prompt exactly as in training; the tests
check this against real training rows. Each task returns:
- a conditional prompt;
- the unconditional prompt for CFG;
- the input images;
- default sampling settings.

| Task | Inputs | Output |
|---|---|---|
| `t2i` | text, optional aspect ratio and area | 1 image |
| `x2i` | text, 1+ images | 1 image |
| `scene_gen` | robot arm type, 4-line scene description, end-effector pose (proprioception) | 3 views: head, left wrist, right wrist |
| `scene_edit` | edit instruction(s), 1–8 views of one scene | the edited views |

## Scene generation

**Arm types** for `scene_gen`: `AgiBot G1`, `AgiBot G2`, `ARX Robot`, `AgileX Aloha`.

**Proprioception** is a dict with six keys: `left_ee_pos` (3 numbers), `left_ee_quat_xyzw` (4), and
`left_gripper_pos` (1), plus the same three for `right_`. It is rounded to 3 decimals and serialized
as compact JSON. When it is omitted, one of the arm's default poses is used.

**Scene descriptions** use four lines:
`Workspace: …` / `Objects: …` / `Lighting: …` / `Background: …`.

## Scene editing

**Edit instructions** follow the training sentence forms (`prompts.EDIT_SENTENCE_FORMS`):

```
Replace the <source> with <target>.
Change the <aspects> of the <source> to <appearance>, keeping its shape, size and position as in the input.
Change the lighting to <target>.
Add <a/an target> on/near <reference>.
Remove the <source>.
Move the <source> <N> cm left|right|forward|backward.   /   Move the <source> <N> degrees clockwise|counterclockwise.
```

Up to four edits can be combined in one request with `prompts.join_edits`.

## Image encoding

Input views are resized to about 512×512 pixels, keeping the aspect ratio, with both sides rounded
to multiples of 16. In the token sequence an image is written as:

```
<|image start|>H*W<|image token|> row_0 <|extra_200|> row_1 … row_{H-1} <|image end|>
```

Visual token ids are `151854 + code`.
