"""OpenCV-based bounding-box and performance overlays."""

from collections import Counter

import cv2
import numpy as np

from yolo_rt.detector import Detection


def annotate_frame(
    frame: np.ndarray,
    detections: list[Detection],
    names: dict[int, str],
    fps: float | None = None,
    latency_ms: float | None = None,
) -> np.ndarray:
    """Draw detections and optional performance metrics onto a frame."""
    output = frame.copy()
    for detection in detections:
        x1, y1, x2, y2 = (int(round(value)) for value in detection.xyxy)
        color = _class_color(detection.class_id)
        cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)
        label = (
            f"{names.get(detection.class_id, str(detection.class_id))} {detection.confidence:.2f}"
        )
        if detection.track_id is not None:
            label = f"#{detection.track_id} {label}"
        cv2.putText(
            output,
            label,
            (x1, max(y1 - 8, 18)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            2,
            cv2.LINE_AA,
        )
    if fps is not None or latency_ms is not None:
        metrics = []
        if fps is not None:
            metrics.append(f"FPS {fps:.1f}")
        if latency_ms is not None:
            metrics.append(f"{latency_ms:.1f} ms")
        cv2.putText(
            output,
            " | ".join(metrics),
            (12, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (40, 220, 40),
            2,
            cv2.LINE_AA,
        )
    return output


def class_counts(detections: list[Detection], names: dict[int, str]) -> dict[str, int]:
    """Count detections by display class name."""
    counts = Counter(names.get(item.class_id, str(item.class_id)) for item in detections)
    return dict(counts)


def _class_color(class_id: int) -> tuple[int, int, int]:
    """Return a stable BGR color for a class ID."""
    return (
        int((37 * class_id + 70) % 205 + 50),
        int((17 * class_id + 100) % 155 + 100),
        int((29 * class_id + 30) % 205 + 50),
    )
