"""Shared Streamlit utilities and cached model resources."""

import hashlib
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np
import streamlit as st

from yolo_rt.config import AppSettings, load_settings
from yolo_rt.detector import Detection, Detector
from yolo_rt.export import detection_records, write_detections_csv, write_detections_json

MODEL_CHOICES = (
    "yolo26n.pt",
    "yolo26s.pt",
    "yolo26m.pt",
    "yolo26l.pt",
    "yolo26x.pt",
    "yolo11n.pt",
    "yolo11s.pt",
    "yolo11m.pt",
)


class UploadedBytes(Protocol):
    """Minimal protocol for Streamlit-uploaded content."""

    def getvalue(self) -> bytes:
        """Return the uploaded file contents."""


@st.cache_resource(show_spinner="Loading YOLO weights…")
def get_detector(model_path: str) -> Detector:
    """Cache one detector per model path across Streamlit reruns."""
    detector = Detector(model_path)
    _ = detector.names
    return detector


@st.cache_data
def get_settings() -> AppSettings:
    """Cache YAML and environment settings for the current app process."""
    return load_settings()


def persist_uploaded_weights(uploaded_file: UploadedBytes) -> str:
    """Store an uploaded weights file under a content-addressed cache path."""
    payload = uploaded_file.getvalue()
    digest = hashlib.sha256(payload).hexdigest()
    destination = Path(".cache") / "weights" / f"{digest}.pt"
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists():
        destination.write_bytes(payload)
    return str(destination)


def decode_image(payload: bytes) -> np.ndarray:
    """Decode uploaded image bytes into a BGR array or raise a clear error."""
    image = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("The uploaded file is not a readable image.")
    return image


def display_detection_exports(
    frames: list[tuple[int, float, list[Detection], dict[int, str]]],
    prefix: str,
) -> None:
    """Render CSV and JSON download buttons for detections."""
    records = detection_records(frames)
    csv_path = Path(".cache") / f"{prefix}_detections.csv"
    json_path = Path(".cache") / f"{prefix}_detections.json"
    write_detections_csv(records, csv_path)
    write_detections_json(records, json_path)
    csv_col, json_col = st.columns(2)
    csv_col.download_button(
        "Download detections CSV",
        data=csv_path.read_bytes(),
        file_name=f"{prefix}_detections.csv",
        mime="text/csv",
    )
    json_col.download_button(
        "Download detections JSON",
        data=json_path.read_bytes(),
        file_name=f"{prefix}_detections.json",
        mime="application/json",
    )
