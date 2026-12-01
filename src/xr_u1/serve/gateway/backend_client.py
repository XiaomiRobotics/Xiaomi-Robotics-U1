"""Client for the U1 model backend ``POST /v1/completions``."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import requests
from PIL import Image

from .config import settings
from .errors import BackendError, BackendUnavailable
from .images import from_base64

logger = logging.getLogger("xr_u1.gateway.backend")


@dataclass
class BackendResult:
    images: list[Image.Image]
    texts: list[str] = field(default_factory=list)
    usage: dict[str, Any] = field(default_factory=dict)
    finish_reason: str | None = None


class BackendClient:
    def __init__(self, url: str | None = None, timeout: float | None = None) -> None:
        self.url = (url or settings.backend_url).rstrip("/")
        self.timeout = settings.backend_timeout if timeout is None else timeout

    def health(self) -> bool:
        try:
            return requests.get(f"{self.url}/health", timeout=5).status_code == 200
        except requests.RequestException:
            return False

    def complete(self, prompt: str, uncond_prompt: str, images_b64: list[str], sampling: dict[str, Any]) -> BackendResult:
        payload = {"model": "xiaomi-robotics-u1", "prompt": prompt, "uncond_prompt": uncond_prompt,
                   "images": images_b64, **sampling}
        try:
            resp = requests.post(f"{self.url}/v1/completions", json=payload, timeout=(10, self.timeout))
        except requests.ConnectionError as exc:
            raise BackendUnavailable(f"U1 model backend unreachable at {self.url}: {exc}") from exc
        except requests.RequestException as exc:
            raise BackendError(f"backend request failed: {exc}") from exc
        if resp.status_code == 503:
            raise BackendUnavailable(f"U1 model backend not ready: {resp.text[:300]}")
        if resp.status_code != 200:
            raise BackendError(f"U1 model backend returned HTTP {resp.status_code}: {resp.text[:500]}")
        try:
            data = resp.json()
            choice = (data.get("choices") or [{}])[0]
            images, texts = [], []
            for item in choice.get("multimodal_content") or []:
                if item.get("type") == "image":
                    images.append(from_base64(item["content"]))
                elif item.get("content"):
                    texts.append(str(item["content"]))
        except Exception as exc:
            raise BackendError(f"cannot parse backend response: {type(exc).__name__}: {exc}") from exc
        return BackendResult(images=images, texts=texts, usage=data.get("usage") or {},
                          finish_reason=choice.get("finish_reason"))
