"""FSDP2 trainer for AR and ScanAR (single node, 8 GPUs by default).

    torchrun --nproc_per_node 8 -m xr_u1.train --config configs/train/scanar_32b.yaml

Micro-batch size is one sequence per GPU; ``global_batch`` sequences per optimizer step are reached by
gradient accumulation. Checkpoints are torch.distributed.checkpoint (DCP) directories with model,
optimizer and step; ``--export-hf`` writes a Hugging Face directory from a checkpoint.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import torch
import torch.distributed as dist

from .data import BlendedDataset, collate, load_data_config
from .modeling import TeacherModel, U1TrainModel, build_lm, init_rotary, load_hf_weights, shard


@dataclass
class DistillConfig:
    teacher: Optional[str] = None  # HF path of the frozen AR teacher; None disables distillation
    weight_start: float = 0.3
    weight_end: float = 0.1
    steps: int = 1000  # distillation is active for the first `steps` optimizer steps, then off
    temperature: float = 2.0

    def weight(self, step: int) -> float:
        if self.teacher is None or step >= self.steps:
            return 0.0
        return self.weight_start + (self.weight_end - self.weight_start) * min(1.0, step / max(self.steps - 1, 1))


@dataclass
class TrainConfig:
    model: str  # HF checkpoint to start from
    data: str  # data config (see xr_u1.train.data)
    output_dir: str
    objective: str = "scanar"  # "ar" | "scanar"
    max_len: int = 8192
    steps: int = 10000
    global_batch: int = 512
    lr: float = 1e-5
    min_lr: float = 1e-6
    warmup_steps: int = 100
    betas: tuple[float, float] = (0.9, 0.95)
    eps: float = 1e-8
    weight_decay: float = 0.0
    grad_clip: float = 5.0
    image_weight: float = 1.0
    text_weight: float = 1.0
    gradient_checkpointing: bool = True
    seed: int = 42
    num_workers: int = 2
    log_every: int = 1
    save_every: int = 500
    keep_last: int = 2
    save_final: bool = True  # checkpoint after the last step
    export_final: bool = True  # write <output_dir>/hf_final after training
    distill: DistillConfig = field(default_factory=DistillConfig)

    @classmethod
    def load(cls, path: str, overrides: list[str] = ()) -> "TrainConfig":
        import yaml

        raw = yaml.safe_load(Path(path).read_text())
        for ov in overrides:  # key=value or distill.key=value
            k, _, v = ov.partition("=")
            node = raw
            *parents, leaf = k.split(".")
            for p in parents:
                node = node.setdefault(p, {})
            node[leaf] = yaml.safe_load(v)
        distill = DistillConfig(**_coerce_floats(DistillConfig, raw.pop("distill", {}) or {}))
        if "betas" in raw:
            raw["betas"] = tuple(float(b) for b in raw["betas"])
        return cls(**_coerce_floats(cls, raw), distill=distill)


def _coerce_floats(cls, raw: dict) -> dict:
    """YAML 1.1 reads ``5e-6`` (no decimal point) as a string; convert such values of float fields."""
    for f in dataclasses.fields(cls):
        if f.type == "float" and isinstance(raw.get(f.name), str):
            raw[f.name] = float(raw[f.name])
    return raw


def lr_at(cfg: TrainConfig, step: int) -> float:
    if step < cfg.warmup_steps:
        return cfg.lr * (step + 1) / cfg.warmup_steps
    p = min(1.0, (step - cfg.warmup_steps) / max(cfg.steps - cfg.warmup_steps, 1))
    return cfg.min_lr + 0.5 * (cfg.lr - cfg.min_lr) * (1 + math.cos(math.pi * p))


def log(msg: str) -> None:
    if dist.get_rank() == 0:
        print(time.strftime("[%H:%M:%S] ") + msg, flush=True)


# --------------------------------------------------------------------------- checkpoints
def _ckpt_dirs(root: Path) -> list[Path]:
    return sorted((p for p in root.glob("step_*") if (p / "done").exists()), key=lambda p: int(p.name[5:]))


def save_checkpoint(model, optim, step: int, cfg: TrainConfig) -> None:
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.state_dict import get_state_dict

    root = Path(cfg.output_dir)
    out = root / f"step_{step:07d}"
    msd, osd = get_state_dict(model, optim)
    dcp.save({"model": msd, "optim": osd}, checkpoint_id=str(out))
    dist.barrier()
    if dist.get_rank() == 0:
        (out / "trainer_state.json").write_text(json.dumps({"step": step, "config": dataclasses.asdict(cfg)}, indent=2))
        (out / "done").touch()
        for old in _ckpt_dirs(root)[: -cfg.keep_last]:
            shutil.rmtree(old, ignore_errors=True)
    dist.barrier()
    log(f"saved {out}")


def load_checkpoint(model, optim, path: Path) -> int:
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict

    msd, osd = get_state_dict(model, optim)
    state = {"model": msd, "optim": osd}
    dcp.load(state, checkpoint_id=str(path))
    set_state_dict(model, optim, model_state_dict=state["model"], optim_state_dict=state["optim"])
    return json.loads((path / "trainer_state.json").read_text())["step"]


@torch.no_grad()
def export_hf(model: U1TrainModel, src_model_dir: str, out_dir: str, shard_bytes: int = 5 << 30) -> None:
    """Gather parameters one at a time and write bf16 safetensors shards from rank 0."""
    from safetensors.torch import save_file
    from torch.distributed.tensor import DTensor

    out = Path(out_dir)
    rank = dist.get_rank()
    if rank == 0:
        out.mkdir(parents=True, exist_ok=True)
    buf, size, files, weight_map = {}, 0, [], {}

    def flush():
        nonlocal buf, size
        if rank == 0 and buf:
            name = f"model-{len(files) + 1:05d}.safetensors"
            save_file(buf, str(out / name), metadata={"format": "pt"})
            files.append(name)
            weight_map.update({k: name for k in buf})
        buf, size = {}, 0

    for name, p in model.lm.named_parameters():
        t = p.full_tensor() if isinstance(p, DTensor) else p
        if rank == 0:
            buf[name] = t.to(torch.bfloat16).cpu().contiguous()
            size += buf[name].numel() * 2
        del t
        if size >= shard_bytes:
            flush()
    flush()
    if rank == 0:
        total = len(files)
        renamed = {}
        for i, f in enumerate(files):
            new = f"model-{i + 1:05d}-of-{total:05d}.safetensors"
            (out / f).rename(out / new)
            renamed[f] = new
        index = {"metadata": {}, "weight_map": {k: renamed[v] for k, v in weight_map.items()}}
        (out / "model.safetensors.index.json").write_text(json.dumps(index, indent=2))
        for f in Path(src_model_dir).iterdir():
            if f.suffix in (".json", ".py", ".tiktoken") and not f.name.startswith("model.safetensors"):
                shutil.copyfile(f, out / f.name)
        print(f"exported HF checkpoint to {out}", flush=True)
    dist.barrier()


# --------------------------------------------------------------------------- main loop
def setup_model(cfg: TrainConfig, device):
    attn = "flex_attention" if cfg.objective == "scanar" else "sdpa"
    lm = build_lm(cfg.model, attn, torch.float32, cfg.gradient_checkpointing)
    model = U1TrainModel(lm, cfg.objective, cfg.image_weight, cfg.text_weight)
    shard(model, lm)
    model.to_empty(device=device)
    load_hf_weights(model, "lm.", cfg.model, device)
    init_rotary(lm, device)
    teacher = None
    if cfg.distill.teacher:
        tlm = build_lm(cfg.distill.teacher, "sdpa", torch.bfloat16, gradient_checkpointing=False)
        teacher = TeacherModel(tlm)
        shard(teacher, tlm)
        teacher.to_empty(device=device)
        load_hf_weights(teacher, "lm.", cfg.distill.teacher, device)
        init_rotary(tlm, device)
        teacher.eval()
    return model, teacher


def train(cfg: TrainConfig, resume: bool = True) -> None:
    rank, world = dist.get_rank(), dist.get_world_size()
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
    if cfg.global_batch % world:
        raise ValueError(f"global_batch {cfg.global_batch} must be a multiple of world size {world}")
    accum = cfg.global_batch // world
    torch.manual_seed(cfg.seed)

    model, teacher = setup_model(cfg, device)
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        (no_decay if p.ndim < 2 else decay).append(p)
    optim = torch.optim.AdamW([{"params": decay, "weight_decay": cfg.weight_decay},
                               {"params": no_decay, "weight_decay": 0.0}],
                              lr=cfg.lr, betas=cfg.betas, eps=cfg.eps, foreach=True)
    start = 0
    ckpts = _ckpt_dirs(Path(cfg.output_dir)) if resume else []
    if ckpts:
        start = load_checkpoint(model, optim, ckpts[-1])
        log(f"resumed from {ckpts[-1]} (step {start})")

    ds = BlendedDataset(load_data_config(cfg.data), cfg.objective, cfg.max_len, cfg.seed, rank, world,
                        start_index=start * accum)
    log(f"data sources:\n{ds.describe()}")
    loader = iter(torch.utils.data.DataLoader(ds, batch_size=1, collate_fn=collate, num_workers=cfg.num_workers,
                                              prefetch_factor=4 if cfg.num_workers else None,
                                              persistent_workers=cfg.num_workers > 0))
    log(f"objective={cfg.objective} world={world} accum={accum} global_batch={cfg.global_batch}")
    model.train()
    t_last, tok_count = time.time(), 0
    for step in range(start, cfg.steps):
        for g in optim.param_groups:
            g["lr"] = lr_at(cfg, step)
        dw = cfg.distill.weight(step)
        sums = torch.zeros(6, device=device)  # loss, image_ce, text_ce, kl, image_tokens, text_tokens
        for _ in range(accum):
            (s,) = next(loader)
            tl = teacher(s) if (teacher is not None and dw > 0) else None
            out = model(s, tl, dw, cfg.distill.temperature)
            (out["loss"] / accum).backward()
            sums += torch.stack([out["loss"].detach(), out.get("image_ce", sums[1] * 0), out.get("text_ce", sums[2] * 0),
                                 out.get("distill_kl", sums[3] * 0), out["image_tokens"].float(), out["text_tokens"].float()])
            tok_count += s.real_len
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip, foreach=True)
        gnorm = gnorm.full_tensor() if hasattr(gnorm, "full_tensor") else gnorm
        optim.step()
        optim.zero_grad(set_to_none=True)
        if (step + 1) % cfg.log_every == 0:
            dist.all_reduce(sums)
            n = accum * world
            dt = time.time() - t_last
            toks = torch.tensor(float(tok_count), device=device)
            dist.all_reduce(toks)
            log(f"step {step + 1}/{cfg.steps} loss {sums[0] / n:.4f} image_ce {sums[1] / n:.4f} text_ce {sums[2] / n:.4f}"
                + (f" kl {sums[3] / n:.4f} (w {dw:.3f})" if dw > 0 else "")
                + f" | lr {lr_at(cfg, step):.2e} gnorm {float(gnorm):.3f} | {dt / cfg.log_every:.1f}s/step "
                f"{toks.item() / dt / world:.0f} tok/s/gpu | mem {torch.cuda.max_memory_allocated() / 2**30:.1f}GiB")
            t_last, tok_count = time.time(), 0
        if (step + 1) % cfg.save_every == 0 or (step + 1 == cfg.steps and cfg.save_final):
            save_checkpoint(model, optim, step + 1, cfg)
    if cfg.export_final:
        export_hf(model, cfg.model, str(Path(cfg.output_dir) / "hf_final"))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Xiaomi-Robotics-U1 FSDP training")
    ap.add_argument("--config", required=True)
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--export-hf", metavar="OUT_DIR", help="load the latest checkpoint, export it as HF and exit")
    ap.add_argument("overrides", nargs="*", help="config overrides key=value (e.g. steps=50 distill.teacher=null)")
    a = ap.parse_args(argv)
    dist.init_process_group("nccl")
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    cfg = TrainConfig.load(a.config, a.overrides)
    try:
        if a.export_hf:
            device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
            cfg.distill.teacher = None
            model, _ = setup_model(cfg, device)
            ckpts = _ckpt_dirs(Path(cfg.output_dir))
            if ckpts:
                import torch.distributed.checkpoint as dcp
                from torch.distributed.checkpoint.state_dict import get_model_state_dict, set_model_state_dict

                sd = {"model": get_model_state_dict(model)}
                dcp.load(sd, checkpoint_id=str(ckpts[-1]))
                set_model_state_dict(model, sd["model"])
                log(f"loaded {ckpts[-1]}")
            export_hf(model, cfg.model, a.export_hf)
        else:
            train(cfg, resume=not a.no_resume)
    finally:
        dist.destroy_process_group()
