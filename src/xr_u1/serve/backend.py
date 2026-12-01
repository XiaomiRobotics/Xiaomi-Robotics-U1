"""Model backend: ``POST /v1/completions`` for the gateway (or any client).

    xr-u1-serve --model Xiaomi-Robotics-U1 --vision-tokenizer BAAI/Emu3.5-VisionTokenizer --engine vllm --tp 2
    xr-u1-serve --model Xiaomi-Robotics-U1-ScanAR --vision-tokenizer ... --engine hf

Request: ``prompt`` / ``uncond_prompt`` strings with one ``<|VIS_PLH|>`` per entry of ``images``
(base64 PNG/JPEG, sides multiples of 16), plus sampling fields (``guidance_scale``, ``max_tokens``,
``text_*``, ``visual_*``, optional forced output grid ``target_height`` / ``target_width`` in tokens).
Response: ``choices[0].multimodal_content`` = list of ``{"type": "image", "content": <base64 PNG>}``.

Engines
    vllm   AR or ScanAR checkpoints; continuous batching on the patched vLLM (see ``xr-u1-vllm-patch``)
    hf     AR or ScanAR checkpoints with transformers; requests run one at a time
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import io
import logging
import threading
import time
import uuid
from concurrent.futures import Future
from typing import Any, Optional

from PIL import Image

from ..tokens import IDS

logger = logging.getLogger("xr_u1.backend")


def _b64_image(s: str) -> Image.Image:
    return Image.open(io.BytesIO(base64.b64decode(s))).convert("RGB")


def _png_b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


class _Engine:
    """Common interface: submit(request dict) -> Future[(token_ids, finish_reason, prompt_len)]."""

    processor = None

    def encode(self, req: dict):
        from ..processing import resize_for_model

        images = []
        for s in req.get("images") or []:
            img = _b64_image(s)
            if img.width % 16 or img.height % 16:
                raise ValueError(f"image size {img.size} must be a multiple of 16; resize on the client")
            images.append(self.processor.encode_image(resize_for_model(img, size=img.size)))
        cond = self.processor.encode(req["prompt"], images)
        uncond = self.processor.encode(req.get("uncond_prompt") or req["prompt"], images)
        return cond, uncond

    @staticmethod
    def sampling(req: dict, defaults: dict):
        from ..generation.sampling import SamplingConfig

        fields = {**defaults, **{k: v for k, v in req.items() if v is not None}}
        if "max_tokens" in fields:
            fields["max_new_tokens"] = fields["max_tokens"]
        return SamplingConfig.from_dict(fields)

    @staticmethod
    def image_size(req: dict) -> Optional[tuple[int, int]]:
        h, w = req.get("target_height"), req.get("target_width")
        return (int(h), int(w)) if h and w else None


class VLLMEngine(_Engine):
    def __init__(self, args):
        from ..vllm.engine import U1VLLMEngine

        self.engine = U1VLLMEngine(args.model, args.vision_tokenizer, tensor_parallel_size=args.tp,
                                   gpu_memory_utilization=args.gpu_memory_utilization, max_num_seqs=args.max_num_seqs,
                                   seed=args.seed, vq_device=args.vq_device)
        self.processor = self.engine.processor
        self._pending: list[tuple[str, dict, Any, Any, Future]] = []
        self._futures: dict[str, tuple[Future, int]] = {}
        self._lock = threading.Lock()
        self._wake = threading.Event()
        threading.Thread(target=self._loop, daemon=True, name="vllm-engine").start()

    def submit(self, req: dict) -> Future:
        cond, uncond = self.encode(req)
        sampling = self.sampling(req, {})
        if self.engine.decoding == "scanar":  # see HFEngine: ScanAR uses its own sampling and uncond branch
            from ..prompts import SCANAR_SAMPLING

            sampling = sampling.update(**SCANAR_SAMPLING)
            uncond = self.processor.instruction_free_prompt(cond)
        prompt, params = self.engine.build_request_ids(cond, uncond, sampling, self.image_size(req))
        fut: Future = Future()
        rid = uuid.uuid4().hex[:12]
        with self._lock:
            self._pending.append((rid, prompt, params, len(cond), fut))
        self._wake.set()
        return fut

    def _loop(self):
        eng = self.engine.engine
        while True:
            with self._lock:
                pending, self._pending = self._pending, []
            for rid, prompt, params, n, fut in pending:
                try:
                    eng.add_request(rid, prompt, params)
                    self._futures[rid] = (fut, n)
                except Exception as exc:  # noqa: BLE001
                    fut.set_exception(exc)
            if not eng.has_unfinished_requests():
                self._wake.wait(0.05)
                self._wake.clear()
                continue
            try:
                for rid, ids, reason in self.engine.step():
                    fut, n = self._futures.pop(rid, (None, 0))
                    if fut is not None:
                        fut.set_result((ids, reason, n))
            except Exception as exc:  # noqa: BLE001
                logger.exception("engine step failed")
                for fut, _ in self._futures.values():
                    fut.set_exception(exc)
                self._futures.clear()


class HFEngine(_Engine):
    def __init__(self, args):
        from ..generation.hf import U1Generator

        self.gen = U1Generator.from_pretrained(args.model, args.vision_tokenizer, device_map=args.device_map,
                                               vq_device=args.vq_device)
        self.processor = self.gen.processor
        self._lock = threading.Lock()

    def submit(self, req: dict) -> Future:
        fut: Future = Future()

        def run():
            try:
                cond, uncond = self.encode(req)
                sampling = self.sampling(req, {})
                if self.gen.decoding == "scanar":
                    # ScanAR checkpoints use their own evaluated settings (CFG 3, temperature 0.7, top-k 5120)
                    # and the instruction-free unconditional branch they were trained with; the request's
                    # task presets (tuned for AR) are ignored except max_tokens and seed.
                    from ..prompts import SCANAR_SAMPLING

                    sampling = sampling.update(header="sample", **SCANAR_SAMPLING)
                    uncond = self.processor.instruction_free_prompt(cond)
                if sampling.guidance_scale == 1.0:
                    uncond = None
                with self._lock:
                    ids = self.gen.generate_ids(cond, uncond, sampling, self.image_size(req))
                reason = "stop" if ids and ids[-1] == IDS.eos else "length"
                fut.set_result((ids, reason, len(cond)))
            except Exception as exc:  # noqa: BLE001
                fut.set_exception(exc)

        threading.Thread(target=run, daemon=True).start()
        return fut


try:
    from pydantic import BaseModel, ConfigDict

    class CompletionRequest(BaseModel):
        model_config = ConfigDict(extra="allow")
        prompt: str
        uncond_prompt: Optional[str] = None
        images: list[str] = []
        max_tokens: Optional[int] = None
        guidance_scale: Optional[float] = None
        seed: Optional[int] = None
except ImportError:  # serve extra not installed
    CompletionRequest = None  # type: ignore[assignment,misc]


def build_app(engine: _Engine, model_name: str):
    from fastapi import FastAPI, HTTPException

    app = FastAPI(title="Xiaomi-Robotics-U1 backend")

    @app.get("/health")
    def health():
        return {"status": "ok", "model": model_name}

    @app.get("/v1/models")
    def models():
        return {"object": "list", "data": [{"id": model_name, "object": "model"}]}

    @app.post("/v1/completions")
    async def completions(req: CompletionRequest):
        t0 = time.time()
        body = req.model_dump()
        try:
            fut = engine.submit(body)
            ids, reason, n_prompt = await asyncio.wrap_future(fut)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        out = engine.processor.postprocess(ids)
        content = [{"type": "image", "content": _png_b64(im)} for im in out.images]
        if out.text.strip():
            content.insert(0, {"type": "text", "content": out.text})
        return {
            "id": f"cmpl-{uuid.uuid4().hex[:12]}", "object": "text_completion", "model": model_name,
            "choices": [{"index": 0, "finish_reason": reason, "multimodal_content": content}],
            "usage": {"prompt_tokens": n_prompt, "completion_tokens": len(ids), "seconds": round(time.time() - t0, 2)},
        }

    return app


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--vision-tokenizer", required=True)
    ap.add_argument("--engine", choices=["vllm", "hf"], default="vllm")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18000)
    ap.add_argument("--tp", type=int, default=1, help="vllm: tensor parallel size")
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    ap.add_argument("--max-num-seqs", type=int, default=16, help="vllm: sequences per batch (2 per request)")
    ap.add_argument("--device-map", default="cuda", help="hf: transformers device_map (e.g. auto)")
    ap.add_argument("--vq-device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    engine = VLLMEngine(a) if a.engine == "vllm" else HFEngine(a)
    import uvicorn

    uvicorn.run(build_app(engine, a.model.rstrip("/").split("/")[-1]), host=a.host, port=a.port, workers=1)


if __name__ == "__main__":
    main()
