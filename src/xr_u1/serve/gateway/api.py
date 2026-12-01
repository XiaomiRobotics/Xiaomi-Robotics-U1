"""FastAPI gateway: POST /api/generate for t2i, x2i, scene_gen and scene_edit.

Run:  xr-u1-gateway --port 8000   (or: uvicorn xr_u1.serve.gateway.api:app --port 8000)

Endpoints: POST /api/generate, POST /api/jobs + GET /api/jobs/{id} (async), POST /api/enhance (prompt
rewriting only, no generation), GET /api/sampling_defaults, GET /api/scene_gen/robots, GET /api/records.
"""

from __future__ import annotations

import logging
import time
import uuid
from pathlib import Path
from typing import Any, Literal, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from .config import settings
from .errors import BackendError, BackendUnavailable, RequestError
from .images import load_image, to_base64_png
from .jobs import JobError, JobStore
from .pipeline import Pipeline, TaskInput
from .records import RecordStore
from .scene_gen import ARM_TYPES, ROBOT_SLUGS, default_poses
from .templates import DEFAULT_SAMPLING

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
logger = logging.getLogger("xr_u1.gateway.api")


class SamplingOverride(BaseModel):
    """Sampling fields a request may override; unknown fields are rejected.

    ScanAR backends always use their own evaluated settings (CFG 3, temperature 0.7, top-k 5120);
    on them only ``max_tokens`` and ``seed`` take effect.
    """
    model_config = ConfigDict(extra="forbid")

    guidance_scale: Optional[float] = Field(None, gt=0)
    max_tokens: Optional[int] = Field(None, gt=0)
    seed: Optional[int] = Field(None, ge=0)
    text_top_k: Optional[int] = Field(None, gt=0)
    text_top_p: Optional[float] = Field(None, gt=0, le=1)
    text_temperature: Optional[float] = Field(None, gt=0)
    visual_top_k: Optional[int] = Field(None, gt=0)
    visual_top_p: Optional[float] = Field(None, gt=0, le=1)
    visual_temperature: Optional[float] = Field(None, gt=0)


class GenerateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    task_type: Literal["t2i", "x2i", "scene_gen", "scene_edit"]
    instruction: str = Field(..., max_length=8000,
                             description="t2i/x2i: prompt; scene_gen: scene description; scene_edit: edit instruction")
    images: list[str] = Field(default_factory=list, description="URLs, data URIs or base64; x2i and scene_edit only")
    robot_arm_type: Optional[str] = Field(None, description="scene_gen: AgiBot G1 / AgiBot G2 / ARX Robot / AgileX Aloha")
    proprio: Optional[dict[str, Any]] = Field(None, description="scene_gen: six-key EE pose; default pose when omitted")
    enhance_prompt: bool = Field(True, description="Rewrite / expand the instruction with the VLM")
    aspect_ratio: Literal["auto", "1:1", "4:3", "3:4", "16:9", "9:16", "3:2", "2:3", "21:9"] = Field(
        "auto", description="t2i: output aspect ratio; auto lets the model choose the size")
    image_area: Optional[int] = Field(None, description="t2i: 262144 (512x512) or 1048576 (1024x1024, default)")
    sampling: Optional[SamplingOverride] = None


class EnhanceRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    task_type: Literal["t2i", "x2i", "scene_gen", "scene_edit"]
    instruction: str = Field(..., max_length=8000)
    images: list[str] = Field(default_factory=list, description="x2i: optional; scene_edit: all views (required)")


app = FastAPI(title="Xiaomi-Robotics-U1", version="0.1.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
pipeline = Pipeline()
jobs = JobStore()
records = RecordStore(None if settings.records_dir.lower() in ("off", "none", "0") else Path(settings.records_dir))
WEB_DIR = Path(__file__).resolve().parents[1] / "web"


@app.get("/health")
def health() -> dict[str, Any]:
    backend_ok = pipeline.backend.health()
    return {"status": "ok" if backend_ok else "degraded", "backend_url": pipeline.backend.url,
            "backend_ready": backend_ok, "vlm_enabled": pipeline.vlm.enabled, "vlm_model": pipeline.vlm.model}


def _run(req: GenerateRequest, request_id: str) -> dict[str, Any]:
    """Run one request and record it; raises JobError with the HTTP status for failures."""
    t0 = time.time()
    images: list = []
    request_meta = {**req.model_dump(exclude={"images"}), "num_images": len(req.images)}
    try:
        response, out_images = _execute(req, request_id, images)
    except JobError as exc:
        records.save(record_id=request_id, task_type=req.task_type, request=request_meta, input_images=images,
                     created_at=t0, finished_at=time.time(),
                     error={"status_code": exc.status_code, "detail": exc.detail})
        raise
    except Exception as exc:
        records.save(record_id=request_id, task_type=req.task_type, request=request_meta, input_images=images,
                     created_at=t0, finished_at=time.time(),
                     error={"status_code": 500, "detail": f"{type(exc).__name__}: {exc}"})
        raise
    records.save(record_id=request_id, task_type=req.task_type, request=request_meta, input_images=images,
                 created_at=t0, finished_at=time.time(),
                 result={k: v for k, v in response.items() if k != "generated_images"}, output_images=out_images)
    return response


def _execute(req: GenerateRequest, request_id: str, images: list) -> tuple[dict[str, Any], list]:
    """Load the inputs into ``images`` (kept for the record even on failure) and run the pipeline."""
    t0 = time.time()
    if len(req.images) > settings.max_input_images:
        raise JobError(400, f"at most {settings.max_input_images} images per request")
    logger.info("[%s] task=%s images=%d enhance=%s", request_id, req.task_type, len(req.images), req.enhance_prompt)
    try:
        for i, s in enumerate(req.images):
            images.append(load_image(s, f"images[{i}]"))
        task = TaskInput(
            task_type=req.task_type, instruction=req.instruction, images=images,
            robot_arm_type=req.robot_arm_type, proprio=req.proprio, enhance_prompt=req.enhance_prompt,
            aspect_ratio=req.aspect_ratio, image_area=req.image_area,
            sampling=req.sampling.model_dump(exclude_none=True) if req.sampling else {},
        )
        out = pipeline.run(task)
    except RequestError as exc:
        logger.warning("[%s] bad request: %s", request_id, exc)
        raise JobError(400, str(exc)) from exc
    except BackendUnavailable as exc:
        logger.error("[%s] backend unavailable: %s", request_id, exc)
        raise JobError(503, str(exc)) from exc
    except BackendError as exc:
        logger.error("[%s] backend error: %s", request_id, exc)
        raise JobError(502, str(exc)) from exc
    elapsed = round(time.time() - t0, 2)
    logger.info("[%s] done: %d image(s) in %.1fs (attempts=%d)", request_id, len(out.images), elapsed, out.attempts)
    return {
        "success": True,
        "request_id": request_id,
        "task_type": req.task_type,
        "elapsed_sec": elapsed,
        "num_input_images": len(images),
        "num_generated_images": len(out.images),
        "generated_images": [to_base64_png(img) for img in out.images],
        "image_sizes": [list(img.size) for img in out.images],
        "view_names": out.view_names,
        "prompt_info": out.prompt_info,
        "usage": out.usage,
        "attempts": out.attempts,
        "timings": out.timings,
    }, out.images


# Plain ``def`` endpoints run in FastAPI's thread pool, so long generations do not block other requests.
@app.post("/api/generate")
def generate(req: GenerateRequest) -> dict[str, Any]:
    try:
        return _run(req, uuid.uuid4().hex[:12])
    except JobError as exc:
        raise HTTPException(exc.status_code, exc.detail) from exc


@app.post("/api/enhance")
def enhance(req: EnhanceRequest) -> dict[str, Any]:
    """Rewrite an instruction with the VLM without generating. Send the result back to /api/generate
    with ``enhance_prompt: false`` to use it as is (or edit it first)."""
    if not pipeline.vlm.enabled:
        raise HTTPException(503, "prompt rewriting is not configured on this gateway (set VLM_URL)")
    if len(req.images) > settings.max_input_images:
        raise HTTPException(400, f"at most {settings.max_input_images} images per request")
    try:
        images = [load_image(s, f"images[{i}]") for i, s in enumerate(req.images)]
        pr = pipeline.enhance(TaskInput(task_type=req.task_type, instruction=req.instruction, images=images))
    except RequestError as exc:
        raise HTTPException(400, str(exc)) from exc
    return {"task_type": req.task_type, "input_instruction": pr.input_instruction,
            "processed_instruction": pr.instruction, "enhanced": pr.enhanced, "elapsed_sec": pr.seconds,
            "vlm_model": pipeline.vlm.model, **pr.info}


@app.post("/api/jobs")
def submit_job(req: GenerateRequest) -> dict[str, Any]:
    """Asynchronous variant of /api/generate: returns a job id; poll GET /api/jobs/{job_id}."""
    return jobs.submit(req.task_type, lambda job_id: _run(req, job_id))


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str) -> dict[str, Any]:
    job = jobs.get(job_id)
    if job is None:
        raise HTTPException(404, f"unknown or expired job {job_id}")
    return job


@app.get("/api/sampling_defaults")
def sampling_defaults() -> dict[str, Any]:
    """Effective default sampling parameters of every task (what a request without ``sampling`` uses)."""
    return {task: dict(values) for task, values in DEFAULT_SAMPLING.items()}


@app.get("/api/scene_gen/robots")
def scene_gen_robots() -> dict[str, Any]:
    """Robot types, their static asset folders under /robots/, and the default initial poses."""
    return {"robots": [{"arm_type": arm, "slug": ROBOT_SLUGS[arm],
                        "default_poses": [{"id": pid, "proprio": proprio} for pid, proprio in default_poses(arm)]}
                       for arm in ARM_TYPES]}


@app.get("/api/records")
def list_records(task_type: Optional[Literal["t2i", "x2i", "scene_gen", "scene_edit"]] = None,
                 status: Optional[Literal["done", "failed"]] = None, q: Optional[str] = None,
                 limit: int = Query(50, ge=1, le=500), offset: int = Query(0, ge=0)) -> dict[str, Any]:
    """Recorded requests, newest first, optionally filtered by task, status or a text query."""
    if not records.enabled:
        return {"enabled": False, "total": 0, "offset": offset, "items": []}
    return {"enabled": True, **records.list(task_type=task_type, status=status, query=q, limit=limit, offset=offset)}


@app.get("/api/records/{record_id}")
def get_record(record_id: str) -> dict[str, Any]:
    record = records.get(record_id)
    if record is None:
        raise HTTPException(404, f"unknown record {record_id}")
    return record


@app.get("/api/records/{record_id}/files/{name}")
def get_record_file(record_id: str, name: str) -> FileResponse:
    path = records.file(record_id, name)
    if path is None:
        raise HTTPException(404, f"unknown file {name} of record {record_id}")
    return FileResponse(path)


if WEB_DIR.is_dir():
    app.mount("/", StaticFiles(directory=WEB_DIR, html=True), name="web")


def main(argv=None) -> None:
    """``xr-u1-gateway``: serve the web UI and /api/* (one worker: jobs live in process memory)."""
    import argparse

    import uvicorn

    ap = argparse.ArgumentParser(description="Xiaomi-Robotics-U1 web gateway")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args(argv)
    uvicorn.run(app, host=a.host, port=a.port, workers=1)


if __name__ == "__main__":
    main()
