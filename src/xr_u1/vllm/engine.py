"""AR and ScanAR generation with (patched) vLLM 0.11.0.

Each request is a cond / uncond pair scheduled together; the patched logits processor applies CFG on
visual tokens, forces EOL / EOI / header tokens and switches between text and visual sampling
settings. The model is vLLM's stock ``Qwen3ForCausalLM``.

ScanAR checkpoints (``"decoding": "scanar"`` in config.json) decode every image row after the first in one
step: the patched scheduler feeds a whole row per step, a FlashAttention hook gives row tokens in-row
visibility, and the model runner samples the next row with CFG (see ``vllm/v1/worker/xr_u1_scanar.py``).

    engine = U1VLLMEngine("Xiaomi-Robotics-U1", vision_tokenizer="BAAI/Emu3.5-VisionTokenizer",
                          tensor_parallel_size=2)
    outs = engine.generate([prompts.t2i("a red apple"), prompts.scene_gen("g1", scene)])
"""
from __future__ import annotations

import itertools
import time
from typing import Any, Iterable, Optional, Sequence

from ..processing import EncodedPrompt, GeneratedOutput, U1Processor
from ..prompts import TaskPrompt
from ..tokens import IDS
from ..generation.sampling import SamplingConfig


class U1VLLMEngine:
    def __init__(self, model: str, vision_tokenizer: Optional[str] = None, tensor_parallel_size: int = 1,
                 gpu_memory_utilization: float = 0.85, max_num_seqs: int = 16, max_num_batched_tokens: int = 65536,
                 max_model_len: Optional[int] = None, seed: int = 0, vq_device: str = "cuda:0",
                 enforce_eager: bool = False, decoding: Optional[str] = None, **llm_kwargs: Any):
        from transformers import AutoTokenizer
        from vllm import LLM

        from .patch import ensure_patched

        ensure_patched()
        import json
        from pathlib import Path

        tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
        self.processor = U1Processor(tokenizer, None)
        cfg_file = Path(model) / "config.json"
        self.decoding = decoding or (json.loads(cfg_file.read_text()).get("decoding", "ar") if cfg_file.exists() else "ar")
        resolution_map = {self.processor.encode_text(c)[0]: c for c in "0123456789*"}
        if max_num_seqs % 2:
            raise ValueError("max_num_seqs must be even (every request is a cond / uncond pair)")
        compilation = None if enforce_eager else {
            "full_cuda_graph": True, "backend": "cudagraph",
            "cudagraph_capture_sizes": list(range(1, max_num_seqs + 1)),
        }
        self.llm = LLM(
            model,
            trust_remote_code=True,
            tensor_parallel_size=tensor_parallel_size,
            gpu_memory_utilization=gpu_memory_utilization,
            max_num_seqs=max_num_seqs,
            max_num_batched_tokens=max_num_batched_tokens,
            max_model_len=max_model_len,
            enable_chunked_prefill=False,
            enable_prefix_caching=False,
            generation_config="vllm",
            seed=seed,
            enforce_eager=enforce_eager,
            scheduler_cls="vllm.v1.core.sched.batch_scheduler.Scheduler",
            compilation_config=compilation,
            additional_config={
                "boi_token_id": IDS.boi, "soi_token_id": IDS.img, "eol_token_id": IDS.eol, "eoi_token_id": IDS.eoi,
                "visual_token_offset": IDS.visual_offset, "resolution_map": resolution_map,
                "scanar": self.decoding == "scanar",
            },
            disable_cascade_attn=True,
            **llm_kwargs,
        )
        self.engine = self.llm.llm_engine
        if vision_tokenizer is not None:  # after the engine so that CUDA is not initialized before vLLM forks
            from ..models.vision_tokenizer import IBQ

            self.processor.vq = IBQ.from_pretrained(vision_tokenizer, device=vq_device)
        self.max_model_len = int(self.engine.model_config.max_model_len)
        self._ids = itertools.count()

    # ------------------------------------------------------------------ requests
    def build_request(self, task: TaskPrompt, sampling: Optional[SamplingConfig] = None):
        """TaskPrompt -> (prompt dict, SamplingParams)."""
        sampling = sampling or self.default_sampling(task)
        cond = self.processor.encode(task.prompt, task.images)
        if self.decoding == "scanar":  # the unconditional branch ScanAR was trained with
            uncond = self.processor.instruction_free_prompt(cond)
        else:
            uncond = self.processor.encode(task.uncond_prompt, task.images)
        return self.build_request_ids(cond, uncond, sampling, task.image_size)

    def default_sampling(self, task: TaskPrompt) -> SamplingConfig:
        base = dict(task.sampling)
        if self.decoding == "scanar":
            from ..prompts import SCANAR_SAMPLING

            base.update(SCANAR_SAMPLING)
        return SamplingConfig.from_dict(base)

    def build_request_ids(self, cond: EncodedPrompt, uncond: EncodedPrompt, sampling: SamplingConfig,
                          image_size: Optional[tuple[int, int]] = None):
        from vllm import SamplingParams
        from vllm.sampling_params import RequestOutputKind

        if cond.position_ids is not None:
            raise ValueError("the conditional prompt must use contiguous positions")
        shift = _position_shift(uncond)
        extra: dict[str, Any] = {
            "guidance_scale": sampling.guidance_scale,
            "text_top_k": sampling.text_top_k, "text_top_p": sampling.text_top_p,
            "text_temperature": sampling.text_temperature,
            "visual_top_k": sampling.visual_top_k, "visual_top_p": sampling.visual_top_p,
            "visual_temperature": sampling.visual_temperature,
            "cfg_decay": "none", "cfg_min": 1.0, "cfg_total_images": 1,
        }
        if shift is not None:
            extra["uncond_position_shift"] = [list(seg) for seg in shift]
        if image_size is not None:  # force the "H*W" header
            h, w = image_size
            extra.update(height=h, width=w, area=256 * h * w)
        max_tokens = min(sampling.max_new_tokens, self.max_model_len - max(len(cond), len(uncond)))
        params = SamplingParams(
            temperature=sampling.text_temperature, top_k=sampling.text_top_k, top_p=sampling.text_top_p,
            max_tokens=max_tokens, stop_token_ids=[IDS.eos], detokenize=False, seed=sampling.seed, extra_args=extra,
            output_kind=RequestOutputKind.FINAL_ONLY,  # children are then reported as '0<rid>' / '1<rid>'
        )
        prompt = {"prompt_token_ids": cond.input_ids, "uncond_prompt_token_ids": uncond.input_ids}
        return prompt, params

    def add_request(self, task: TaskPrompt, sampling: Optional[SamplingConfig] = None) -> str:
        rid = f"u1-{next(self._ids)}"
        prompt, params = self.build_request(task, sampling)
        self.engine.add_request(rid, prompt, params)
        return rid

    @staticmethod
    def parent_id(output_request_id: str) -> Optional[str]:
        """Child outputs are named '0<rid>' (cond) and '1<rid>' (uncond); keep the cond one."""
        return output_request_id[1:] if output_request_id.startswith("0") else None

    def step(self) -> list[tuple[str, list[int], str]]:
        """One engine step -> finished (request_id, token_ids, finish_reason) of conditional branches."""
        done = []
        for out in self.engine.step():
            rid = self.parent_id(out.request_id)
            if rid is not None and out.finished:
                c = out.outputs[0]
                done.append((rid, list(c.token_ids), c.finish_reason))
        return done

    # ------------------------------------------------------------------ offline
    def generate(self, tasks: Sequence[TaskPrompt], sampling: Optional[SamplingConfig | Iterable] = None,
                 decode_images: bool = True) -> list[GeneratedOutput]:
        samplings = list(sampling) if isinstance(sampling, (list, tuple)) else [sampling] * len(tasks)
        order = {self.add_request(t, s): i for i, (t, s) in enumerate(zip(tasks, samplings))}
        results: list[Optional[GeneratedOutput]] = [None] * len(tasks)
        t0 = time.time()
        while self.engine.has_unfinished_requests():
            for rid, ids, reason in self.step():
                out = self.processor.postprocess(ids, decode_images=decode_images)
                out.finish_reason = reason  # type: ignore[attr-defined]
                out.seconds = time.time() - t0  # type: ignore[attr-defined]
                results[order[rid]] = out
        return results  # type: ignore[return-value]


def _position_shift(p: EncodedPrompt) -> Optional[list[tuple[int, int]]]:
    """Uncond positions as piecewise offsets ``[(cut, shift), ...]``: from position ``cut`` on (up to the
    next cut) the position is ``i + shift``. None if contiguous.

    The instruction-free prompt of ScanAR drops the instruction text, and for x2i also the text
    between the input images and the answer, so it can have several gaps.
    """
    if p.position_ids is None:
        return None
    pos = p.position_ids
    if any(b <= a for a, b in zip(pos, pos[1:])):
        raise ValueError("unconditional positions must be strictly increasing")
    segs: list[tuple[int, int]] = []
    shift = 0
    for i, v in enumerate(pos):
        if v - i != shift:
            shift = v - i
            segs.append((i, shift))
    return segs or None
