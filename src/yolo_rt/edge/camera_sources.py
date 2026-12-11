"""Asynchronous wrappers for USB/CSI, RTSP, and ESP32-CAM MJPEG sources."""

import asyncio
from dataclasses import dataclass
from time import time_ns
from typing import Any

import cv2
import numpy as np


@dataclass(frozen=True)
class CapturedFrame:
    """A BGR image with UTC capture time in nanoseconds."""

    image: np.ndarray
    captured_at_ns: int


class CameraSource:
    """OpenCV frame source moved to worker threads for asyncio applications."""

    def __init__(self, camera_id: str, source: str | int, csi_pipeline: str | None = None) -> None:
        self.camera_id = camera_id
        self.source = source
        self.csi_pipeline = csi_pipeline
        self._capture: cv2.VideoCapture | None = None
        self._closed = False

    async def open(self) -> None:
        """Open this camera source without blocking the event loop."""
        await asyncio.to_thread(self._open_sync)

    async def read(self) -> CapturedFrame | None:
        """Read one frame asynchronously; return ``None`` at end-of-stream."""
        if self._closed:
            return None
        captured_at_ns = time_ns()
        ok, image = await asyncio.to_thread(self._read_sync)
        if not ok or image is None:
            return None
        return CapturedFrame(image=image, captured_at_ns=captured_at_ns)

    async def close(self) -> None:
        """Release camera resources in a worker thread."""
        self._closed = True
        await asyncio.to_thread(self._close_sync)

    def _open_sync(self) -> None:
        selected: str | int = self.csi_pipeline or self.source
        if isinstance(selected, int):
            self._capture = cv2.VideoCapture(
                selected, cv2.CAP_DSHOW if hasattr(cv2, "CAP_DSHOW") else cv2.CAP_ANY
            )
        else:
            self._capture = cv2.VideoCapture(selected)
        if not self._capture.isOpened():
            self._capture.release()
            self._capture = None
            raise OSError(f"Could not open camera source '{self.source}' ({self.camera_id})")

    def _read_sync(self) -> tuple[bool, np.ndarray | None]:
        if self._capture is None:
            raise RuntimeError(f"Camera {self.camera_id} is not open")
        return self._capture.read()

    def _close_sync(self) -> None:
        if self._capture is not None:
            self._capture.release()
            self._capture = None


def source_from_config(camera: dict[str, Any]) -> CameraSource:
    """Construct a source from ``id``, ``source``, and optional ``csi_pipeline``."""
    camera_id = camera.get("id")
    source = camera.get("source")
    if not isinstance(camera_id, str) or not camera_id:
        raise ValueError("Camera config requires a non-empty id")
    if not isinstance(source, (str, int)):
        raise ValueError(f"Camera {camera_id} requires a string URL or USB camera index")
    pipeline = camera.get("csi_pipeline")
    return CameraSource(camera_id, source, pipeline if isinstance(pipeline, str) else None)
