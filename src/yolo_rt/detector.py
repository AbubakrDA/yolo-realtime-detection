"""Ultralytics model wrapper with typed, framework-independent detections."""

from dataclasses import dataclass
from pathlib import Path
from threading import RLock
from typing import Any

import numpy as np
from loguru import logger

from yolo_rt.config import InferenceConfig
from yolo_rt.utils import resolve_device


@dataclass(frozen=True)
class Detection:
    """One object detection in image pixel coordinates."""

    xyxy: tuple[float, float, float, float]
    confidence: float
    class_id: int
    track_id: int | None = None


class Detector:
    """Lazy-loaded YOLO detector, safe for serialized concurrent inference."""

    def __init__(self, model_path: str | Path, model: Any | None = None) -> None:
        candidate = Path(model_path)
        local_weights = Path("weights") / candidate.name
        if candidate.parent == Path(".") and not candidate.is_file() and local_weights.is_file():
            candidate = local_weights
        self.model_path = str(candidate)
        self._model: Any | None = model
        self._lock = RLock()

    @property
    def model(self) -> Any:
        """Load and return the underlying Ultralytics model."""
        with self._lock:
            if self._model is None:
                path = Path(self.model_path)
                if path.suffix.lower() == ".pt" and not path.exists():
                    logger.info("Loading model weights {}", self.model_path)
                try:
                    from ultralytics import YOLO

                    self._model = YOLO(self.model_path)
                except Exception as error:
                    raise RuntimeError(
                        f"Unable to load model weights '{self.model_path}': {error}"
                    ) from error
            return self._model

    @property
    def names(self) -> dict[int, str]:
        """Return model class labels keyed by integer class ID."""
        names = self.model.names
        if isinstance(names, dict):
            return {int(key): str(value) for key, value in names.items()}
        return {index: str(name) for index, name in enumerate(names)}

    def predict(
        self,
        image: np.ndarray,
        config: InferenceConfig | None = None,
    ) -> list[Detection]:
        """Run single-frame object detection."""
        return self._infer(image, config or InferenceConfig(), tracking=False)

    def track(
        self,
        image: np.ndarray,
        config: InferenceConfig | None = None,
        tracker_path: str | Path | None = None,
    ) -> list[Detection]:
        """Run persistent object tracking for one frame."""
        selected = config or InferenceConfig(tracking=True)
        kwargs: dict[str, Any] = {}
        if tracker_path is not None:
            kwargs["tracker"] = str(tracker_path)
        return self._infer(image, selected, tracking=True, extra_kwargs=kwargs)

    def _infer(
        self,
        image: np.ndarray,
        config: InferenceConfig,
        tracking: bool,
        extra_kwargs: dict[str, Any] | None = None,
    ) -> list[Detection]:
        if image.ndim not in (2, 3) or image.size == 0:
            raise ValueError("image must be a non-empty image array")
        device = resolve_device(config.device)
        kwargs: dict[str, Any] = {
            "source": image,
            "conf": config.confidence,
            "iou": config.iou,
            "imgsz": config.imgsz,
            "device": device,
            "classes": config.classes,
            "max_det": config.max_det,
            "half": config.half and device not in ("cpu", "mps"),
            "verbose": False,
        }
        kwargs.update(extra_kwargs or {})
        with self._lock:
            if tracking:
                results = self.model.track(persist=True, **kwargs)
            else:
                results = self.model.predict(**kwargs)
        if not results:
            return []
        return self._parse_result(results[0])

    @staticmethod
    def _parse_result(result: Any) -> list[Detection]:
        """Convert an Ultralytics Results instance to core detections."""
        boxes = getattr(result, "boxes", None)
        if boxes is None:
            return []
        xyxy = _as_numpy(getattr(boxes, "xyxy", None))
        confidence = _as_numpy(getattr(boxes, "conf", None))
        classes = _as_numpy(getattr(boxes, "cls", None))
        if xyxy is None or confidence is None or classes is None:
            return []
        track_ids = _as_numpy(getattr(boxes, "id", None))
        detections: list[Detection] = []
        for index, coordinates in enumerate(xyxy):
            track_id = None
            if track_ids is not None and index < len(track_ids):
                raw_id = track_ids[index]
                if np.isfinite(raw_id):
                    track_id = int(raw_id)
            detections.append(
                Detection(
                    xyxy=(
                        float(coordinates[0]),
                        float(coordinates[1]),
                        float(coordinates[2]),
                        float(coordinates[3]),
                    ),
                    confidence=float(confidence[index]),
                    class_id=int(classes[index]),
                    track_id=track_id,
                )
            )
        return detections


def _as_numpy(value: Any) -> np.ndarray | None:
    """Convert tensors or array-like values to NumPy without requiring torch."""
    if value is None:
        return None
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value)
