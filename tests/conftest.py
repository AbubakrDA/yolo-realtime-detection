"""Shared deterministic fixtures for core tests."""

from typing import Any

import numpy as np
import pytest


class FakeBoxes:
    """Minimal Results.boxes stand-in for an Ultralytics model."""

    def __init__(self) -> None:
        self.xyxy = np.array([[10.0, 20.0, 40.0, 60.0]], dtype=np.float32)
        self.conf = np.array([0.9], dtype=np.float32)
        self.cls = np.array([1.0], dtype=np.float32)
        self.id = np.array([7.0], dtype=np.float32)


class FakeResult:
    """Minimal Ultralytics result object."""

    def __init__(self) -> None:
        self.boxes = FakeBoxes()


class FakeYOLO:
    """Recorder that provides predictable detections without model downloads."""

    names = {0: "person", 1: "bicycle"}

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.model = self

    def predict(self, **kwargs: Any) -> list[FakeResult]:
        self.calls.append(("predict", kwargs))
        return [FakeResult()]

    def track(self, **kwargs: Any) -> list[FakeResult]:
        self.calls.append(("track", kwargs))
        return [FakeResult()]

    def parameters(self) -> list[Any]:
        return []

    def info(self, verbose: bool = False) -> tuple[int, int, int, float]:
        return (0, 0, 0, 4.2)


@pytest.fixture
def tiny_image() -> np.ndarray:
    """A fixed tiny BGR image for non-network detector tests."""
    return np.zeros((32, 32, 3), dtype=np.uint8)


@pytest.fixture
def fake_yolo() -> FakeYOLO:
    """An Ultralytics-compatible test double."""
    return FakeYOLO()
