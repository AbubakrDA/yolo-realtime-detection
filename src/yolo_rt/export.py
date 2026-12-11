"""Detection serialization and annotated-video output helpers."""

import csv
import json
import math
from collections.abc import Iterable
from itertools import chain
from pathlib import Path

import cv2
import numpy as np
from loguru import logger

from yolo_rt.detector import Detection

EXPORT_FIELDS = [
    "frame",
    "timestamp",
    "class",
    "conf",
    "x1",
    "y1",
    "x2",
    "y2",
    "track_id",
]


def detection_records(
    frames: Iterable[tuple[int, float, list[Detection], dict[int, str]]],
) -> list[dict[str, int | float | str | None]]:
    """Flatten frame detections to the documented CSV/JSON schema."""
    records: list[dict[str, int | float | str | None]] = []
    for frame_index, timestamp, detections, names in frames:
        for detection in detections:
            x1, y1, x2, y2 = detection.xyxy
            records.append(
                {
                    "frame": frame_index,
                    "timestamp": timestamp,
                    "class": names.get(detection.class_id, str(detection.class_id)),
                    "conf": detection.confidence,
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2,
                    "track_id": detection.track_id,
                }
            )
    return records


def write_detections_csv(
    records: list[dict[str, int | float | str | None]], output_path: str | Path
) -> Path:
    """Write flattened detections to CSV and return the output path."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=EXPORT_FIELDS)
        writer.writeheader()
        writer.writerows(records)
    return path


def write_detections_json(
    records: list[dict[str, int | float | str | None]], output_path: str | Path
) -> Path:
    """Write flattened detections to JSON and return the output path."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(records, indent=2), encoding="utf-8")
    return path


def write_video(
    frames: Iterable[np.ndarray],
    output_path: str | Path,
    fps: float,
) -> Path:
    """Encode same-sized BGR frames to an MP4 file."""
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("fps must be greater than zero")
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame_iterator = iter(frames)
    try:
        first_frame = next(frame_iterator)
    except StopIteration as error:
        raise ValueError("Cannot write a video with no frames") from error
    if first_frame.ndim != 3 or first_frame.shape[2] != 3:
        raise ValueError("Video frames must be three-channel BGR images")
    height, width = first_frame.shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        raise OSError(f"Unable to open video writer for {path}")
    try:
        for frame in chain((first_frame,), frame_iterator):
            if frame.ndim != 3 or frame.shape[2] != 3:
                raise ValueError("Video frames must be three-channel BGR images")
            if frame.shape[:2] != (height, width):
                raise ValueError("All video frames must have identical dimensions")
            writer.write(np.ascontiguousarray(frame))
    finally:
        writer.release()
    logger.info("Wrote annotated video to {}", path)
    return path


def export_onnx(
    model_path: str | Path,
    imgsz: int = 640,
    opset: int = 17,
    dynamic: bool = False,
    simplify: bool = False,
) -> Path:
    """Export Ultralytics weights to ONNX and return the generated file path."""
    try:
        from ultralytics import YOLO

        result = YOLO(str(model_path)).export(
            format="onnx", imgsz=imgsz, opset=opset, dynamic=dynamic, simplify=simplify
        )
    except Exception as error:
        raise RuntimeError(f"ONNX export failed for '{model_path}': {error}") from error
    return Path(result)
