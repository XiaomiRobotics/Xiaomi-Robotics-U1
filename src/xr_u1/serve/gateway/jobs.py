"""In-memory asynchronous jobs: submit a generation, poll its status.

Generations take 20-70 s; the web page submits a job and polls, so proxies
with short read timeouts and page reloads do not lose the result. Jobs live
only in this process and expire after ``JOB_TTL_SECONDS``.
"""

from __future__ import annotations

import os
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable

JOB_WORKERS = int(os.environ.get("JOB_WORKERS", "8"))
JOB_TTL_SECONDS = float(os.environ.get("JOB_TTL_SECONDS", "3600"))
JOB_MAX_KEPT = int(os.environ.get("JOB_MAX_KEPT", "200"))


class JobError(Exception):
    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


class JobStore:
    def __init__(self, workers: int = JOB_WORKERS) -> None:
        self._executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="wm-job")
        self._jobs: dict[str, dict[str, Any]] = {}
        self._lock = threading.Lock()

    def submit(self, task_type: str, fn: Callable[[str], dict[str, Any]]) -> dict[str, Any]:
        """Queue ``fn(job_id)``; returns the job without its result."""
        job_id = uuid.uuid4().hex[:12]
        job = {"job_id": job_id, "task_type": task_type, "status": "queued", "created_at": time.time(),
               "started_at": None, "finished_at": None, "result": None, "error": None}
        with self._lock:
            self._prune()
            self._jobs[job_id] = job
        self._executor.submit(self._run, job_id, fn)
        return self.get(job_id, include_result=False)

    def _run(self, job_id: str, fn: Callable[[str], dict[str, Any]]) -> None:
        self._update(job_id, status="running", started_at=time.time())
        try:
            result = fn(job_id)
            self._update(job_id, status="done", result=result, finished_at=time.time())
        except JobError as exc:
            self._update(job_id, status="failed", error={"status_code": exc.status_code, "detail": exc.detail},
                         finished_at=time.time())
        except Exception as exc:  # keep the worker alive; report the error to the client
            self._update(job_id, status="failed", error={"status_code": 500, "detail": f"{type(exc).__name__}: {exc}"},
                         finished_at=time.time())

    def _update(self, job_id: str, **changes: Any) -> None:
        with self._lock:
            if job_id in self._jobs:
                self._jobs[job_id].update(changes)

    def get(self, job_id: str, include_result: bool = True) -> dict[str, Any] | None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            view = {k: v for k, v in job.items() if include_result or k != "result"}
        now = time.time()
        start = view["started_at"] or now
        view["queue_sec"] = round(start - view["created_at"], 1)
        view["run_sec"] = round((view["finished_at"] or now) - start, 1) if view["started_at"] else 0.0
        return view

    def _prune(self) -> None:
        now = time.time()
        finished = [(j["finished_at"], k) for k, j in self._jobs.items() if j["finished_at"]]
        for finished_at, key in finished:
            if now - finished_at > JOB_TTL_SECONDS:
                del self._jobs[key]
        finished = sorted((j["finished_at"], k) for k, j in self._jobs.items() if j["finished_at"])
        for _, key in finished[:max(0, len(self._jobs) - JOB_MAX_KEPT)]:
            del self._jobs[key]
