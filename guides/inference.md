# Inference

U1 runs with 🤗 transformers or with vLLM (continuous batching), for both AR and ScanAR checkpoints.
Prompts for every task are described in [tasks_and_prompts.md](tasks_and_prompts.md).

## Installation

```bash
conda create -n xr-u1 python=3.12 -y && conda activate xr-u1
pip install -e ".[serve,train]"   # transformers inference, training, web service
pip install -e ".[vllm]"          # optional: vLLM inference (AR and ScanAR)
xr-u1-vllm-patch                  # patch the installed vllm==0.11.0 (once; --check / --revert)
```

Model names below (`Xiaomi-Robotics-U1`, `Xiaomi-Robotics-U1-ScanAR`) stand for local checkpoint
directories, e.g. downloaded with `huggingface-cli download XiaomiRobotics/Xiaomi-Robotics-U1-ScanAR
--local-dir Xiaomi-Robotics-U1-ScanAR`. The vision tokenizer is fetched from the Hub on first use.
Each 34B checkpoint takes about 68 GB in bf16. We recommend one GPU with 96 GB or more, or two GPUs
(for example 2 × 80 GB): vLLM with `tensor_parallel_size=2` (`--tp 2` on the command line), or
transformers with `U1Generator.from_pretrained(..., device_map="auto")`, which splits the layers over
both GPUs (`--device-map auto` in `xr-u1-serve`). With vLLM and ScanAR, `--tp 2` on two H20 GPUs cuts a
three-view scene_edit from 17 s to 10.5 s.

Requirements:
- **Common**: torch 2.8 and transformers 4.57.
- **vLLM path**: vLLM 0.11.0, patched as above. The patches add:
  - classifier-free guidance (CFG) as scheduled cond / uncond request pairs;
  - forced image-format tokens;
  - separate text / visual sampling settings;
  - ScanAR row-parallel decoding: the scheduler feeds a whole row per step, a FlashAttention hook
    gives in-row attention, and the model runner samples the next row.

## transformers

```python
from PIL import Image
from xr_u1 import prompts
from xr_u1.generation.hf import U1Generator

gen = U1Generator.from_pretrained("Xiaomi-Robotics-U1-ScanAR", vision_tokenizer="BAAI/Emu3.5-VisionTokenizer")
views = [Image.open(f"examples/assets/g1_white_table_{v}.jpg") for v in ("head", "left", "right")]
out = gen.generate(prompts.scene_edit("Change the lighting to cold blue moonlight.", views))
for i, img in enumerate(out.images):
    img.save(f"view_{i}.png")
```

`U1Generator` reads the decoding mode (`ar` or `scanar`) from the checkpoint config. It runs the
conditional and unconditional branches as one batch of two.

## vLLM

```python
from xr_u1 import prompts
from xr_u1.vllm.engine import U1VLLMEngine

engine = U1VLLMEngine("Xiaomi-Robotics-U1", vision_tokenizer="BAAI/Emu3.5-VisionTokenizer",
                      tensor_parallel_size=1)
outs = engine.generate([prompts.t2i("A red apple on a wooden table", aspect_ratio="4:3"), ...])
```

The same class serves ScanAR checkpoints; it reads the decoding mode from `config.json`.

## Command line

```bash
xr-u1-generate --model Xiaomi-Robotics-U1-ScanAR --vision-tokenizer BAAI/Emu3.5-VisionTokenizer \
    --task scene_edit --instruction "Add a yellow rubber duck on the white table." \
    --images examples/assets/g1_white_table_head.jpg examples/assets/g1_white_table_left.jpg examples/assets/g1_white_table_right.jpg --out outputs/
```

See [`examples/`](../examples) for scene generation, text-to-image and batched vLLM use.

## Example cases

[`examples/cases.json`](../examples/cases.json) has five cases for each task: text-to-image at
several sizes, single-image editing, scene generation for all four robots, and multi-view editing with
one case per edit type (replace, transfer, add, remove, move). Run them with either engine and collect
the results into one HTML page:

```bash
python examples/run_cases.py --model Xiaomi-Robotics-U1-ScanAR --vision-tokenizer BAAI/Emu3.5-VisionTokenizer \
    --engine hf --out outputs/cases/scanar_hf
python examples/run_cases.py --model Xiaomi-Robotics-U1-ScanAR --vision-tokenizer BAAI/Emu3.5-VisionTokenizer \
    --engine vllm --out outputs/cases/scanar_vllm     # also times the five cases of a task as one batch
python examples/make_gallery.py outputs/cases/scanar_hf outputs/cases/scanar_vllm --out outputs/cases
```

## Reference timings

One H20 GPU (bf16), one request at a time, mean over the five cases of each task in
[`examples/cases.json`](../examples/cases.json), model loading excluded (`examples/run_cases.py`):

| Task (output) | AR, transformers | AR, vLLM | ScanAR, transformers | ScanAR, vLLM |
|---|--:|--:|--:|--:|
| t2i, 1024² (64×64 tokens) | 305 s | 93 s | 16 s | 9.5 s |
| t2i, 512² (~32×32 tokens) | 48 s | 23 s | 4.6 s | 3.1 s |
| x2i, one 592×448 image | 70 s | 25 s | 7.0 s | 4.8 s |
| scene_gen, three 592×448 views | 251 s | 71 s | 17 s | 9.4 s |
| scene_edit, three 592×448 views | 384 s | 81 s | 31 s | 14 s |

With vLLM, five requests of the same task submitted together finish in about the time of
1.5–3.5 single requests (ScanAR: scene_edit 52 s, t2i 19 s for all five; AR: scene_edit 174 s).

## ScanAR decoding

ScanAR generates the first image row token by token. It generates every later row in a single step:
the token at (r, c) is predicted from the hidden state of the token directly above it, (r − 1, c).

Rows r ≥ 1 are encoded with full attention inside the row. Row 0 is causal while it is being
generated, so once it is complete it is re-encoded once with full in-row attention (the *commit*
pass); those hidden states predict row 1.

ScanAR adds no parameters. It changes only the attention mask and which hidden state predicts each
token. [`xr_u1/scanar/rules.py`](../src/xr_u1/scanar/rules.py) defines the rule once, and both
training and inference use it.
