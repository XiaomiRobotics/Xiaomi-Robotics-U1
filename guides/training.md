# Training

Training uses PyTorch FSDP2 for both the AR and the ScanAR objective, sized for one node with 8 GPUs.

```bash
pip install -e ".[train]"
torchrun --nproc_per_node 8 -m xr_u1.train --config configs/train/scanar_32b.yaml
torchrun --nproc_per_node 8 -m xr_u1.train --config configs/train/ar_32b.yaml steps=100 lr=5.0e-6   # key=value overrides
```

**Data** is a weighted blend of Megatron indexed datasets (`.bin`/`.idx`) with one sample per record:
`<|extra_203|> prompt <|extra_100|> target <|extra_101|><|extra_204|>`. Images are already expanded
to visual tokens. See [`configs/data/example.yaml`](../configs/data/example.yaml). Records longer
than `max_len` are skipped, not truncated.

**Loss.** Text and visual tokens after `<|extra_100|>` are supervised, and image and text
cross-entropy are averaged separately.

**ScanAR training** appends a copy of each target image's first row (the commit pass) and runs one
forward pass with a FlexAttention block mask built from `rules.allowed`. It can optionally distill
from a frozen AR teacher (KL at T = 2, enabled for the first N steps).

**Infrastructure**:
- FSDP2 with bf16 compute and fp32 master weights;
- activation checkpointing and a chunked loss over the 283k-token vocabulary;
- `torch.distributed.checkpoint` checkpoints with automatic resume;
- a Hugging Face export at the end, or on demand with `--export-hf <dir>`.

**Memory.** Full fine-tuning of the 34B model keeps about 16 bytes per parameter (fp32 weights,
gradients and two Adam moments) sharded over the GPUs, so it needs 8 GPUs with 80 GB or more.

## Training on open data

This walk-through builds a small text-to-image + image-editing blend from two MIT-licensed datasets,
checks the whole pipeline with a small random model on one or two GPUs, and then fine-tunes the 34B
model on 8 GPUs.

**1. Download.**

```bash
huggingface-cli download jackyhate/text-to-image-2M --repo-type dataset \
    --include "data_1024_10K/*" --local-dir raw/text-to-image-2M                  # 10k images, 1024², 5 GB
huggingface-cli download TIGER-Lab/OmniEdit-Filtered-1.2M --repo-type dataset \
    --include "data/train-0000[01]-of-00571.parquet" --local-dir raw/OmniEdit     # ~4k edit pairs, 10 GB
```

**2. Tokenize.** [`scripts/prepare_data.py`](../scripts/prepare_data.py) writes each pair with the
same prompt template the model uses at inference (`prompts.t2i` / `prompts.x2i`) and encodes the
images with the vision tokenizer: t2i targets at 1024² (about 4.3k tokens per record), edit inputs and
targets at 512² (about 2.1k tokens). Run one shard per GPU:

```bash
for i in 0 1; do
  CUDA_VISIBLE_DEVICES=$i python scripts/prepare_data.py --task t2i --inputs raw/text-to-image-2M/data_1024_10K/*.tar \
      --model Xiaomi-Robotics-U1 --vision-tokenizer BAAI/Emu3.5-VisionTokenizer \
      --out data/open/t2i --shard $i --num-shards 2 --limit 2000 &
  CUDA_VISIBLE_DEVICES=$i python scripts/prepare_data.py --task x2i --inputs raw/OmniEdit/data/*.parquet \
      --model Xiaomi-Robotics-U1 --vision-tokenizer BAAI/Emu3.5-VisionTokenizer \
      --out data/open/x2i --shard $i --num-shards 2 --limit 2000 &
done; wait
```

[`configs/data/open_t2i_edit.yaml`](../configs/data/open_t2i_edit.yaml) blends the two directories 1:1.

**3. Smoke test with a small model.** A 4-layer model with the U1 tokenizer and vocabulary runs the
same code path on one or two GPUs in minutes:

```bash
python scripts/make_tiny_model.py --like Xiaomi-Robotics-U1 --out checkpoints/u1-tiny
torchrun --nproc_per_node 2 -m xr_u1.train --config configs/train/open_tiny.yaml
# interrupt and rerun: training resumes from the last checkpoint in output_dir
torchrun --nproc_per_node 2 -m xr_u1.train --config configs/train/open_tiny.yaml objective=scanar \
    model=checkpoints/u1-tiny-scanar output_dir=outputs/train/open_tiny_scanar   # after make_tiny_model --like ...-ScanAR
```

**4. Fine-tune the 34B model** on one node with 8 GPUs (set `model:` in the config first):

```bash
torchrun --nproc_per_node 8 -m xr_u1.train --config configs/train/open_32b.yaml
```

Every `log_every` steps rank 0 prints `loss`, `image_ce`, `text_ce`, the learning rate, the gradient
norm, seconds per step, tokens per second per GPU and peak memory.

**Measured** on this blend (about 3.2k tokens per record on average):

| Run | Hardware | Step time | Throughput | Peak memory | Loss |
|---|---|--:|--:|--:|---|
| tiny AR (4 layers, 302M), `global_batch=16` | 2 × H20 | 0.9 s | 27k tok/s/GPU | 7 GiB | image CE 12.4 → 11.3, text CE 3.9 → 0.1 in 250 steps |
| 34B AR, `global_batch=64` | 8 × H20 (141 GB) | 102 s | 250 tok/s/GPU (≈ 68 TFLOPS/GPU with recomputation) | 81 GiB | text CE 0.15 → 0.02; image CE stays at 4.7–4.8 (already-trained model, lr 5e-6, 30 steps) |

Data preparation is bound by the vision tokenizer (fp32): about 1.6 records/s per H20 at 1024²
targets, so the 8k records above take about 40 minutes on two GPUs.
