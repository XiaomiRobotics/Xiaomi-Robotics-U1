"""Image loading, resizing and base64 helpers."""

from __future__ import annotations

import base64
import binascii
import io

import requests
from PIL import Image

from .config import settings
from .errors import RequestError


def _open_bytes(data: bytes, label: str) -> Image.Image:
    if len(data) > settings.max_image_bytes:
        raise RequestError(f"{label}: image is larger than {settings.max_image_bytes} bytes")
    try:
        with Image.open(io.BytesIO(data)) as probe:
            width, height = probe.size
        if width * height > settings.max_image_pixels:
            raise RequestError(f"{label}: image has {width}x{height} pixels, limit is {settings.max_image_pixels}")
        image = Image.open(io.BytesIO(data))
        image.load()
    except RequestError:
        raise
    except Exception as exc:  # PIL raises many exception types for bad input
        raise RequestError(f"{label}: cannot decode image ({type(exc).__name__}: {exc})") from exc
    return image.convert("RGB")


def load_image(value: str, label: str = "image") -> Image.Image:
    """Load an image from an http(s) URL, a data URI or plain base64."""
    if not isinstance(value, str) or not value.strip():
        raise RequestError(f"{label}: empty image")
    value = value.strip()
    if value.startswith(("http://", "https://")):
        if not settings.allow_image_urls:
            raise RequestError(f"{label}: image URLs are disabled on this server")
        try:
            resp = requests.get(value, timeout=30)
            resp.raise_for_status()
        except requests.RequestException as exc:
            raise RequestError(f"{label}: cannot download image: {exc}") from exc
        return _open_bytes(resp.content, label)
    if value.startswith("data:"):
        _, _, value = value.partition(",")
    try:
        data = base64.b64decode(value, validate=False)
    except (binascii.Error, ValueError) as exc:
        raise RequestError(f"{label}: invalid base64 ({exc})") from exc
    return _open_bytes(data, label)


def target_size(image: Image.Image, area: int, ds_factor: int = 16) -> tuple[int, int]:
    """Size with roughly ``area`` pixels, the input aspect ratio, both sides multiples of ds_factor.

    Same formula as ``xr_u1.processing.target_size``.
    """
    width, height = image.size
    aspect_ratio = width / height
    new_height = int((area / aspect_ratio) ** 0.5)
    new_width = int(new_height * aspect_ratio)
    new_height = ((new_height + ds_factor // 2) // ds_factor) * ds_factor
    new_width = ((new_width + ds_factor // 2) // ds_factor) * ds_factor
    return max(new_width, ds_factor), max(new_height, ds_factor)


def smart_resize(image: Image.Image, area: int) -> Image.Image:
    return image.resize(target_size(image, area), Image.BICUBIC)


def to_base64_png(image: Image.Image) -> str:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def from_base64(data: str) -> Image.Image:
    return Image.open(io.BytesIO(base64.b64decode(data))).convert("RGB")


def vlm_image_url(image: Image.Image, max_pixels: int = 512 * 28 * 28) -> str:
    """PNG data URI for VLM input, downscaled to at most ``max_pixels``."""
    width, height = image.size
    if width * height > max_pixels:
        scale = (max_pixels / (width * height)) ** 0.5
        size = (max(16, int(round(width * scale / 16) * 16)), max(16, int(round(height * scale / 16) * 16)))
        image = image.resize(size, Image.LANCZOS)
    return "data:image/png;base64," + to_base64_png(image)
