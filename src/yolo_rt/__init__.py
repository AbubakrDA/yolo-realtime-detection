"""Core library for real-time YOLO detection and reproducible benchmarking."""

from yolo_rt.config import AppSettings, InferenceConfig, load_settings
from yolo_rt.detector import Detection, Detector

__all__ = ["AppSettings", "Detection", "Detector", "InferenceConfig", "load_settings"]

__version__ = "0.1.0"
