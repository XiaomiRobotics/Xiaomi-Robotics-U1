"""Reference generation with Hugging Face transformers (AR and ScanAR decoding).

The checkpoints are stock ``Qwen3ForCausalLM`` models. Generation runs the conditional and the
unconditional (CFG) branch as one batch of 2 over a shared ``DynamicCache``; every forward pass gets
an explicit 4-D boolean attention mask, which is how ScanAR's in-row attention is expressed.

    gen = U1Generator.from_pretrained("Xiaomi-Robotics-U1-ScanAR", vision_tokenizer="BAAI/Emu3.5-VisionTokenizer")
    out = gen.generate(prompts.scene_edit("Remove the red cup.", [head, left, right]))
    out.images  # list[PIL.Image]
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Optional, Sequence

import torch

from ..processing import EncodedPrompt, GeneratedOutput, U1Processor
from ..prompts import SCANAR_SAMPLING, TaskPrompt
from ..tokens import IDS
from .sampling import SamplingConfig, cfg, sample

logger = logging.getLogger(__name__)

CAUSAL, ROW, COMMIT = "causal", "row", "commit"


class KVSession:
    """Batch of sequences sharing one KV cache length; masks built per forward pass.

    Rows are left-padded at prefill so every row has the same cache length afterwards; ``valid``
    marks real (non-pad) cache slots.
    """

    def __init__(self, model):
        from transformers import DynamicCache

        self.model = model
        self.backbone = model.model
        self.cache = DynamicCache()
        self.valid: Optional[torch.Tensor] = None  # [B, L] bool
        self.device = model.lm_head.weight.device
        self.num_forwards = 0

    @property
    def length(self) -> int:
        return 0 if self.valid is None else self.valid.shape[1]

    def prefill(self, prompts: Sequence[EncodedPrompt]) -> torch.Tensor:
        """Returns the hidden state of each prompt's last token, [B, D]."""
        n = max(len(p) for p in prompts)
        ids = torch.full((len(prompts), n), IDS.pad, dtype=torch.long)
        pos = torch.zeros((len(prompts), n), dtype=torch.long)
        valid = torch.zeros((len(prompts), n), dtype=torch.bool)
        for b, p in enumerate(prompts):
            off = n - len(p)
            ids[b, off:] = torch.tensor(p.input_ids)
            pos[b, off:] = torch.tensor(p.positions())
            valid[b, off:] = True
        valid = valid.to(self.device)
        causal = torch.ones(n, n, dtype=torch.bool, device=self.device).tril()
        eye = torch.eye(n, dtype=torch.bool, device=self.device)
        mask = (causal & valid[:, None, :]) | eye  # pads attend to themselves only
        hidden = self._run(ids, pos, mask[:, None], valid)
        return hidden[:, -1]

    def forward(self, ids: torch.Tensor, pos: torch.Tensor, mode: str = CAUSAL, context_len: Optional[int] = None) -> torch.Tensor:
        """Append ``ids`` [B, q] at positions ``pos`` [B, q]; returns hidden states [B, q, D].

        mode
            causal  new tokens attend causally among themselves
            row     an image row plus one control token: row tokens see the whole row (not the control
                    token), the control token sees everything
            commit  query-only pass: tokens see cache slots ``< context_len`` and each other; the cache
                    is rolled back afterwards
        """
        b, q = ids.shape
        old = self.valid
        if mode == COMMIT:
            old = old.clone()
            old[:, context_len:] = False
        if mode == ROW:
            new = torch.ones(q, q, dtype=torch.bool, device=self.device)
            new[: q - 1, q - 1] = False
        elif mode == COMMIT:
            new = torch.ones(q, q, dtype=torch.bool, device=self.device)
        else:
            new = torch.ones(q, q, dtype=torch.bool, device=self.device).tril()
        mask = torch.cat([old[:, None, :].expand(b, q, -1), new.expand(b, q, q)], dim=-1)
        valid = torch.cat([self.valid, torch.ones(b, q, dtype=torch.bool, device=self.device)], dim=1)
        start = self.length
        hidden = self._run(ids, pos, mask[:, None], valid)
        if mode == COMMIT:
            self.cache.crop(start)
            self.valid = self.valid[:, :start]
        return hidden

    @torch.no_grad()
    def _run(self, ids, pos, mask, valid) -> torch.Tensor:
        start = self.length
        q = ids.shape[1]
        out = self.backbone(
            input_ids=ids.to(self.device),
            position_ids=pos.to(self.device),
            attention_mask=mask,
            past_key_values=self.cache,
            use_cache=True,
            cache_position=torch.arange(start, start + q, device=self.device),
        )
        self.valid = valid
        self.num_forwards += 1
        return out.last_hidden_state


@dataclass
class _Branch:
    """Position bookkeeping of one CFG branch."""

    next_pos: int
    aligned: bool = False  # uncond branch reuses the conditional positions


@dataclass
class GenerationStats:
    num_forwards: int = 0
    seconds: float = 0.0
    prompt_tokens: int = 0
    generated_tokens: int = 0
    extra: dict = field(default_factory=dict)


class U1Generator:
    """AR / ScanAR image generation on top of a transformers causal LM."""

    def __init__(self, model, processor: U1Processor, decoding: Optional[str] = None):
        self.model = model.eval()
        self.processor = processor
        self.decoding = decoding or getattr(model.config, "decoding", "ar")
        if self.decoding not in ("ar", "scanar"):
            raise ValueError(f"unknown decoding {self.decoding!r}")
        w = model.lm_head.weight
        self._w_text, self._w_visual = w[: IDS.visual_offset], w[IDS.visual_offset :]
        digits = [processor.encode_text(str(d))[0] for d in range(10)]
        star = processor.encode_text("*")[0]
        self._header_ids = torch.tensor(digits + [star, IDS.img], device=w.device)

    # ----------------------------------------------------------------- loading
    @classmethod
    def from_pretrained(cls, path: str, vision_tokenizer: Optional[str] = None, device_map="cuda",
                        torch_dtype=torch.bfloat16, attn_implementation: str = "sdpa", vq_device: Optional[str] = None,
                        decoding: Optional[str] = None) -> "U1Generator":
        from transformers import AutoModelForCausalLM, AutoTokenizer

        from ..models.vision_tokenizer import IBQ

        tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch_dtype, device_map=device_map,
                                                     attn_implementation=attn_implementation)
        vq = None
        if vision_tokenizer is not None:
            vq = IBQ.from_pretrained(vision_tokenizer, device=vq_device or model.lm_head.weight.device)
        return cls(model, U1Processor(tok, vq), decoding)

    # ------------------------------------------------------------------ logits
    def _text_logits(self, h: torch.Tensor) -> torch.Tensor:
        return h @ self._w_text.T

    def _visual_logits(self, h: torch.Tensor) -> torch.Tensor:
        return h @ self._w_visual.T

    # -------------------------------------------------------------- public API
    def default_sampling(self, task: Optional[TaskPrompt] = None) -> SamplingConfig:
        base = dict(task.sampling) if task is not None else {}
        if self.decoding == "scanar":
            base.update(SCANAR_SAMPLING, header="sample")
        return SamplingConfig.from_dict(base)

    @torch.no_grad()
    def generate(self, task: TaskPrompt, sampling: Optional[SamplingConfig] = None, decode_images: bool = True,
                 uncond: Optional[str] = None) -> GeneratedOutput:
        """Generate for a :class:`TaskPrompt`.

        uncond
            "template"          the task's ``uncond_prompt`` with contiguous positions (AR default)
            "instruction_free"  the conditional prompt with the instruction removed, keeping the
                                conditional positions (ScanAR default, as in its training)
        """
        sampling = sampling or self.default_sampling(task)
        if sampling.max_images is None and task.num_output_images:
            sampling = sampling.update(max_images=task.num_output_images)
        cond = self.processor.encode(task.prompt, task.images)
        uncond_prompt = None
        if sampling.guidance_scale != 1.0:
            mode = uncond or ("instruction_free" if self.decoding == "scanar" else "template")
            if mode == "template":
                uncond_prompt = self.processor.encode(task.uncond_prompt, task.images)
            else:
                uncond_prompt = self.processor.instruction_free_prompt(cond)
        ids = self.generate_ids(cond, uncond_prompt, sampling, image_size=task.image_size)
        out = self.processor.postprocess(ids, decode_images=decode_images)
        out.stats = self.last_stats  # type: ignore[attr-defined]
        return out

    @torch.no_grad()
    def generate_ids(self, cond: EncodedPrompt, uncond: Optional[EncodedPrompt], sampling: SamplingConfig,
                     image_size: Optional[tuple[int, int]] = None) -> list[int]:
        t0 = time.time()
        dev = self.model.lm_head.weight.device
        gen = torch.Generator(device=dev)
        if sampling.seed is not None:
            gen.manual_seed(sampling.seed)
        else:
            gen.seed()
        sess = KVSession(self.model)
        prompts = [cond] if uncond is None else [cond, uncond]
        last = sess.prefill(prompts)  # [B, D]
        branches = [_Branch(cond.positions()[-1] + 1)]
        if uncond is not None:
            aligned = uncond.position_ids is not None
            branches.append(_Branch(uncond.positions()[-1] + 1, aligned))
        out: list[int] = []
        n_images = 0

        def positions(q: int, override: Optional[list[torch.Tensor]] = None) -> torch.Tensor:
            if override is not None:
                return torch.stack(override)
            cpos = torch.arange(branches[0].next_pos, branches[0].next_pos + q)
            rows = [cpos]
            for br in branches[1:]:
                rows.append(cpos if br.aligned else torch.arange(br.next_pos, br.next_pos + q))
            return torch.stack(rows)

        def feed(tokens: list[int] | torch.Tensor, mode: str = CAUSAL) -> torch.Tensor:
            t = torch.as_tensor(tokens, dtype=torch.long).view(1, -1).expand(len(branches), -1)
            q = t.shape[1]
            h = sess.forward(t, positions(q), mode)
            for br in branches:
                br.next_pos += q
            out.extend(int(x) for x in t[0].tolist())
            return h

        while len(out) < sampling.max_new_tokens:
            tok = int(sample(self._text_logits(last[0]), sampling.text_temperature, sampling.text_top_k,
                             sampling.text_top_p, gen))
            if tok == IDS.boi:
                if sampling.max_images is not None and n_images >= sampling.max_images:
                    break
                last = self._image(feed, last, image_size, sampling, gen, branches, sess)
                n_images += 1
                continue
            last = feed([tok])[:, -1]
            if tok == IDS.eos:
                break
        self.last_stats = GenerationStats(sess.num_forwards, time.time() - t0, len(cond), len(out))
        return out

    # ------------------------------------------------------------------ images
    def _image(self, feed, last, image_size, sampling: SamplingConfig, gen, branches, sess) -> torch.Tensor:
        """Generate one image block starting at <|image start|>; returns the hidden after <|image end|>."""
        if image_size is not None:
            h, w = image_size
            last = feed(self.processor.header_ids(h, w))[:, -1]
        else:
            last = feed([IDS.boi])[:, -1]
            header: list[int] = []
            while True:
                logits = self._text_logits(last[0])[self._header_ids]
                temp = 0.0 if sampling.header == "greedy" else sampling.text_temperature
                tok = int(self._header_ids[sample(logits, temp, 0, 1.0, gen)])
                last = feed([tok])[:, -1]
                if tok == IDS.img:
                    break
                header.append(tok)
                if len(header) > 8:
                    raise RuntimeError("malformed image header")
            h, w = self.processor.parse_header(header)
        if self.decoding == "ar":
            return self._image_ar(feed, last, h, w, sampling, gen)
        return self._image_scanar(feed, last, h, w, sampling, gen, branches, sess)

    def _sample_visual(self, hidden: torch.Tensor, sampling: SamplingConfig, gen) -> torch.Tensor:
        """hidden [B, ..., D] (row 0 = cond, row 1 = uncond) -> visual token ids [...]."""
        logits = self._visual_logits(hidden)
        logits = cfg(logits[0], logits[1] if logits.shape[0] > 1 else None, sampling.guidance_scale)
        codes = sample(logits, sampling.visual_temperature, sampling.visual_top_k, sampling.visual_top_p, gen)
        return codes + IDS.visual_offset

    def _image_ar(self, feed, last, h, w, sampling, gen) -> torch.Tensor:
        for r in range(h):
            for c in range(w):
                tok = int(self._sample_visual(last, sampling, gen))
                if c < w - 1:
                    last = feed([tok])[:, -1]
                else:  # row end: feed the control token in the same pass
                    last = feed([tok, IDS.eoi if r == h - 1 else IDS.eol])[:, -1]
        return last

    def _image_scanar(self, feed, last, h, w, sampling, gen, branches, sess) -> torch.Tensor:
        context_len = sess.length  # cache slots before the payload (prompt + header)
        row0_pos = torch.stack([torch.arange(br.next_pos, br.next_pos + w) for br in branches])
        if len(branches) > 1 and branches[1].aligned:
            row0_pos[1] = row0_pos[0]
        row0 = []
        for c in range(w):
            tok = int(self._sample_visual(last, sampling, gen))
            row0.append(tok)
            if c < w - 1:
                last = feed([tok])[:, -1]
            else:
                last = feed([tok, IDS.eoi if h == 1 else IDS.eol])[:, -1]
        if h == 1:
            return last
        # Commit: re-encode row 0 with in-row visibility over the image prefix only.
        ids = torch.tensor(row0).view(1, -1).expand(len(branches), -1)
        prev = sess.forward(ids, row0_pos, COMMIT, context_len=context_len)
        for r in range(1, h):
            row = self._sample_visual(prev, sampling, gen).view(-1).cpu()
            hidden = feed(torch.cat([row, torch.tensor([IDS.eoi if r == h - 1 else IDS.eol])]), ROW)
            prev, last = hidden[:, :w], hidden[:, -1]
        return last
