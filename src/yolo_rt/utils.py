"""Small shared utilities used by the core package."""

import random
from collections.abc import Iterable
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
from loguru import logger


def set_seed(seed: int) -> None:
    """Set Python, NumPy, and available PyTorch seeds.

    Deterministic kernels are requested where supported. PyTorch is optional
    until a model is loaded, so its absence does not prevent non-model tools.
    """
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        logger.debug("PyTorch unavailable; only Python and NumPy seeds were set")


def resolve_device(device: str) -> str | None:
    """Resolve the user-facing device choice to an Ultralytics device value."""
    if device == "auto":
        try:
            import torch
        except ImportError:
            return "cpu"
        if torch.cuda.is_available():
            return "0"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    if device == "cpu":
        return "cpu"
    try:
        import torch
    except ImportError:
        logger.warning("PyTorch is unavailable; using CPU instead of {}", device)
        return "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        logger.warning("CUDA was requested but is unavailable; using CPU")
        return "cpu"
    if device == "mps" and not (
        hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    ):
        logger.warning("MPS was requested but is unavailable; using CPU")
        return "cpu"
    return "0" if device == "cuda" else device


def list_images(path: str | Path) -> list[Path]:
    """Return supported image files in a file or directory, sorted by name."""
    source = Path(path)
    extensions = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
    if source.is_file():
        return [source] if source.suffix.lower() in extensions else []
    if source.is_dir():
        return sorted(
            item
            for item in source.iterdir()
            if item.is_file() and item.suffix.lower() in extensions
        )
    return []


def resolve_stream_source(url: str) -> str:
    """Validate a direct stream URL and optionally resolve YouTube media URLs.

    YouTube extraction is an optional feature requiring the ``youtube`` extra.
    """
    parsed = urlparse(url.strip())
    if parsed.scheme not in {"http", "https", "rtsp", "rtsps"} or not parsed.netloc:
        raise ValueError("Stream URL must use RTSP, RTSPS, HTTP, or HTTPS.")
    hostname = (parsed.hostname or "").lower()
    if hostname in {"youtube.com", "www.youtube.com", "m.youtube.com", "youtu.be"}:
        try:
            import yt_dlp
        except ImportError as error:
            raise RuntimeError(
                "YouTube URLs require the optional dependency: install the `youtube` extra."
            ) from error
        try:
            with yt_dlp.YoutubeDL({"format": "best", "quiet": True, "no_warnings": True}) as client:
                details = client.extract_info(url, download=False)
        except Exception as error:
            raise RuntimeError(f"Unable to resolve the supplied YouTube URL: {error}") from error
        stream_url = details.get("url") if isinstance(details, dict) else None
        if not isinstance(stream_url, str) or not stream_url:
            raise RuntimeError("The supplied YouTube URL did not provide a playable media URL.")
        return stream_url
    return url.strip()


def ensure_nonempty(items: Iterable[object], message: str) -> None:
    """Raise a clear error if an iterable has no items."""
    if not any(True for _ in items):
        raise ValueError(message)
