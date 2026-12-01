"""OpenAI-compatible chat client for the prompt-enhancement VLM."""

from __future__ import annotations

import json
import logging
import re
import time
from typing import Any, Optional

import requests

from .config import settings

logger = logging.getLogger("xr_u1.gateway.vlm")

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
_RETRY_STATUS = {429, 500, 502, 503, 504}


class VLMClient:
    def __init__(
        self,
        url: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
    ) -> None:
        self.url = (url or settings.vlm_url).rstrip("/")
        self.model = model or settings.vlm_model
        self.api_key = settings.vlm_api_key if api_key is None else api_key
        self.timeout = settings.vlm_timeout if timeout is None else timeout
        self.max_retries = settings.vlm_max_retries if max_retries is None else max_retries

    @property
    def enabled(self) -> bool:
        return bool(self.url)

    def chat(self, messages: list[dict[str, Any]], max_tokens: int = 2048, temperature: float = 0.2) -> Optional[str]:
        """Return the reply text, or None when the VLM is disabled or all retries fail."""
        if not self.enabled:
            return None
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        last_error = None
        for attempt in range(1, self.max_retries + 1):
            try:
                resp = requests.post(f"{self.url}/v1/chat/completions", json=payload, headers=headers,
                                     timeout=self.timeout)
                if resp.status_code in _RETRY_STATUS:
                    raise requests.HTTPError(f"HTTP {resp.status_code}: {resp.text[:300]}")
                resp.raise_for_status()
                content = resp.json()["choices"][0]["message"].get("content") or ""
                content = _THINK_RE.sub("", content).strip()
                if content:
                    return content
                last_error = "empty content"
            except Exception as exc:  # network, HTTP or JSON errors are all retried
                last_error = f"{type(exc).__name__}: {exc}"
            logger.warning("VLM call failed (attempt %d/%d): %s", attempt, self.max_retries, last_error)
            if attempt < self.max_retries:
                time.sleep(min(2 ** attempt, 30))
        logger.error("VLM call failed after %d attempts: %s", self.max_retries, last_error)
        return None


def extract_json(text: str | None) -> Optional[Any]:
    """Parse the JSON object in a reply: a ```json fence, else the last balanced {...}."""
    if not text:
        return None
    match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(1))
        except json.JSONDecodeError:
            pass
    depth, end = 0, -1
    for i in range(len(text) - 1, -1, -1):
        if text[i] == "}":
            if depth == 0:
                end = i
            depth += 1
        elif text[i] == "{" and depth > 0:
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(text[i:end + 1])
                except json.JSONDecodeError:
                    return None
    return None


def has_cjk(text: str) -> bool:
    return any("一" <= ch <= "鿿" for ch in text)
