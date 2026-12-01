"""Persistent request records: every generation's input and output, for later review and debugging.

Layout under ``RECORDS_DIR`` (default ``<repo>/records``; set ``RECORDS_DIR=off`` to disable)::

    index.jsonl                         one summary line per record, appended
    20261118/153012_scene_edit_<id>/
        record.json                     request (without image data), result metadata, error
        input_00.png ...                input images as decoded by the gateway
        output_00.png ...               generated images as returned to the client
        thumb.jpg                       small preview for the record list

Records are written after the request finishes (success or failure) and never block it:
a failure to write is logged and ignored.
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from pathlib import Path
from typing import Any

from PIL import Image

logger = logging.getLogger("xr_u1.gateway.records")

THUMB_HEIGHT = 120
_ID_RE = re.compile(r"^[0-9a-f]{6,32}$")
_FILE_RE = re.compile(r"^(input|output)_\d{2}\.png$|^thumb\.jpg$")


def _snippet(text: Any, limit: int = 160) -> str:
    text = " ".join(str(text or "").split())
    return text if len(text) <= limit else text[:limit - 1] + "…"


def _thumbnail(images: list[Image.Image]) -> Image.Image | None:
    if not images:
        return None
    tiles = [img.convert("RGB").resize((max(1, round(img.width * THUMB_HEIGHT / img.height)), THUMB_HEIGHT))
             for img in images[:4]]
    sheet = Image.new("RGB", (sum(t.width for t in tiles) + 4 * (len(tiles) - 1), THUMB_HEIGHT), (20, 24, 30))
    x = 0
    for tile in tiles:
        sheet.paste(tile, (x, 0))
        x += tile.width + 4
    return sheet


class RecordStore:
    def __init__(self, root: Path | None) -> None:
        self.root = root
        self._lock = threading.Lock()
        self._paths: dict[str, Path] = {}
        self._index: list[dict[str, Any]] = []
        if root is not None:
            self._load_index()  # the directory is created on the first write

    @property
    def enabled(self) -> bool:
        return self.root is not None

    def _load_index(self) -> None:
        index = self.root / "index.jsonl"
        if not index.is_file():
            return
        for line in index.read_text(encoding="utf-8").splitlines():
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            path = self.root / item["dir"]
            if path.is_dir():
                self._index.append(item)
                self._paths[item["id"]] = path

    # ------------------------------------------------------------ write
    def save(self, *, record_id: str, task_type: str, request: dict[str, Any], input_images: list[Image.Image],
             created_at: float, finished_at: float, result: dict[str, Any] | None = None,
             output_images: list[Image.Image] | None = None, error: dict[str, Any] | None = None) -> None:
        if self.root is None:
            return
        try:
            self._save(record_id, task_type, request, input_images, created_at, finished_at,
                       result, output_images or [], error)
        except Exception:  # recording must never break a request
            logger.exception("[%s] could not write the record", record_id)

    def _save(self, record_id, task_type, request, input_images, created_at, finished_at,
              result, output_images, error) -> None:
        stamp = time.localtime(created_at)
        rel = Path(time.strftime("%Y%m%d", stamp)) / f"{time.strftime('%H%M%S', stamp)}_{task_type}_{record_id}"
        path = self.root / rel
        path.mkdir(parents=True, exist_ok=True)
        inputs = [f"input_{i:02d}.png" for i in range(len(input_images))]
        outputs = [f"output_{i:02d}.png" for i in range(len(output_images))]
        for name, img in zip(inputs, input_images):
            img.save(path / name)
        for name, img in zip(outputs, output_images):
            img.save(path / name)
        thumb = _thumbnail(output_images or input_images)
        if thumb is not None:
            thumb.save(path / "thumb.jpg", quality=85)
        status = "failed" if error else "done"
        info = (result or {}).get("prompt_info") or {}
        record = {
            "id": record_id, "task_type": task_type, "status": status,
            "created_at": created_at, "finished_at": finished_at,
            "elapsed_sec": round(finished_at - created_at, 2),
            "request": request, "result": result, "error": error,
            "files": {"inputs": inputs, "outputs": outputs, "thumb": "thumb.jpg" if thumb is not None else None},
        }
        (path / "record.json").write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
        summary = {
            "id": record_id, "dir": rel.as_posix(), "task_type": task_type, "status": status,
            "created_at": created_at, "elapsed_sec": record["elapsed_sec"],
            "instruction": _snippet(request.get("instruction")),
            "processed_instruction": _snippet(info.get("processed_instruction")),
            "num_inputs": len(inputs), "num_outputs": len(outputs),
            "image_sizes": (result or {}).get("image_sizes"),
            "error": _snippet((error or {}).get("detail"), 200) if error else None,
            "has_thumb": thumb is not None,
        }
        with self._lock:
            with (self.root / "index.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(summary, ensure_ascii=False) + "\n")
            self._index.append(summary)
            self._paths[record_id] = path

    # ------------------------------------------------------------ read
    def list(self, *, task_type: str | None = None, status: str | None = None, query: str | None = None,
             limit: int = 50, offset: int = 0) -> dict[str, Any]:
        with self._lock:
            items = list(reversed(self._index))
        if task_type:
            items = [i for i in items if i["task_type"] == task_type]
        if status:
            items = [i for i in items if i["status"] == status]
        if query:
            q = query.lower()
            items = [i for i in items if q in i["instruction"].lower() or q in (i["processed_instruction"] or "").lower()
                     or q in i["id"]]
        return {"total": len(items), "offset": offset, "items": items[offset:offset + limit]}

    def get(self, record_id: str) -> dict[str, Any] | None:
        path = self._path(record_id)
        if path is None:
            return None
        return json.loads((path / "record.json").read_text(encoding="utf-8"))

    def file(self, record_id: str, name: str) -> Path | None:
        """Path of one stored image, or None; only the generated file names are allowed."""
        path = self._path(record_id)
        if path is None or not _FILE_RE.match(name):
            return None
        target = path / name
        return target if target.is_file() else None

    def _path(self, record_id: str) -> Path | None:
        if not _ID_RE.match(record_id or ""):
            return None
        with self._lock:
            return self._paths.get(record_id)
