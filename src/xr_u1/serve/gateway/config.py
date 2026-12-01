"""Gateway settings, read once from environment variables at import time."""

from __future__ import annotations

import os
from dataclasses import dataclass


def _env(name: str, default: str) -> str:
    value = os.environ.get(name)
    return default if value is None or value == "" else value


@dataclass(frozen=True)
class Settings:
    # Model backend (xr_u1.serve.backend, POST /v1/completions)
    backend_url: str = _env("U1_BACKEND_URL", "http://127.0.0.1:18000")
    backend_timeout: float = float(_env("U1_BACKEND_TIMEOUT", "1800"))
    # Total attempts when the model returns the wrong number of images.
    backend_max_attempts: int = int(_env("U1_BACKEND_MAX_ATTEMPTS", "2"))

    # Optional OpenAI-compatible VLM (/v1/chat/completions) that rewrites / expands instructions.
    # Leave VLM_URL empty to disable rewriting; requests then use the instruction as given.
    vlm_url: str = _env("VLM_URL", "")
    vlm_model: str = _env("VLM_MODEL", "")
    vlm_api_key: str = _env("VLM_API_KEY", "")
    vlm_timeout: float = float(_env("VLM_TIMEOUT", "300"))
    vlm_max_retries: int = int(_env("VLM_MAX_RETRIES", "3"))

    # Request limits
    max_input_images: int = int(_env("MAX_INPUT_IMAGES", "8"))
    max_image_bytes: int = int(_env("MAX_IMAGE_BYTES", str(32 * 1024 * 1024)))
    max_image_pixels: int = int(_env("MAX_IMAGE_PIXELS", str(4096 * 4096)))
    allow_image_urls: bool = _env("ALLOW_IMAGE_URLS", "0") not in ("0", "false", "False")

    # Request records (records.py); "off" disables recording.
    records_dir: str = _env("RECORDS_DIR", "records")


settings = Settings()
