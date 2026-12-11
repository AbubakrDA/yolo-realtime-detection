"""Deterministic inference benchmark runner and environment capture."""

import csv
import importlib.metadata
import json
import platform
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import Any

import cv2
import numpy as np
from loguru import logger

from yolo_rt.config import InferenceConfig
from yolo_rt.detector import Detector
from yolo_rt.metrics import summarize_latencies
from yolo_rt.utils import list_images, resolve_device, set_seed

SUPPORTED_FORMATS = ("pytorch", "onnx")
MAX_BENCHMARK_FRAMES = 32


class BenchmarkRunner:
    """Run reproducible image or video inference timing experiments."""

    def __init__(
        self,
        warmup_runs: int = 5,
        timed_runs: int = 100,
        seed: int = 42,
    ) -> None:
        if warmup_runs < 0 or timed_runs < 1:
            raise ValueError("warmup_runs must be >= 0 and timed_runs must be >= 1")
        self.warmup_runs = warmup_runs
        self.timed_runs = timed_runs
        self.seed = seed

    def run(
        self,
        model_path: str | Path,
        source: str | Path,
        config: InferenceConfig,
        model_format: str = "pytorch",
        dataset_yaml: str | Path | None = None,
    ) -> dict[str, Any]:
        """Benchmark one model and input source and return a flat result row."""
        if model_format not in SUPPORTED_FORMATS:
            raise ValueError(f"Unsupported model format '{model_format}'")
        set_seed(self.seed)
        resolved_model_path = Path(model_path)
        if model_format == "onnx" and resolved_model_path.suffix.lower() != ".onnx":
            resolved_model_path = self._export_onnx(resolved_model_path, config.imgsz)
        detector = Detector(resolved_model_path)
        frames = self._load_source(
            Path(source), max_frames=min(max(self.timed_runs, 1), MAX_BENCHMARK_FRAMES)
        )
        if not frames:
            raise ValueError(f"No readable images or video frames found at '{source}'")
        for _ in range(self.warmup_runs):
            detector.predict(frames[0], config)
        latencies: list[float] = []
        for index in range(self.timed_runs):
            frame = frames[index % len(frames)]
            started = perf_counter()
            detector.predict(frame, config)
            latencies.append((perf_counter() - started) * 1000)
        stats = summarize_latencies(latencies)
        row: dict[str, Any] = {
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "model": str(model_path),
            "format": model_format,
            "source": str(source),
            "warmup_runs": self.warmup_runs,
            "timed_runs": self.timed_runs,
            "mean_latency_ms": stats.mean_ms,
            "p50_latency_ms": stats.p50_ms,
            "p95_latency_ms": stats.p95_ms,
            "fps": 1000 / stats.mean_ms if stats.mean_ms else 0.0,
            "parameters_m": self._parameter_count(detector),
            "gflops": self._gflops(detector, config.imgsz),
            "map50_95": None,
            "imgsz": config.imgsz,
            "confidence": config.confidence,
            "iou": config.iou,
            "device": config.device,
        }
        if dataset_yaml is not None:
            row["map50_95"] = self._validate(detector, dataset_yaml, config)
        return row

    def save(
        self,
        rows: list[dict[str, Any]],
        output_dir: str | Path,
        config: dict[str, Any],
    ) -> tuple[Path, Path]:
        """Save benchmark rows as CSV plus config/environment JSON metadata."""
        if not rows:
            raise ValueError("Cannot save an empty benchmark result set")
        destination = Path(output_dir)
        destination.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        csv_path = destination / f"{stamp}.csv"
        metadata_path = destination / f"{stamp}.json"
        fieldnames = list(dict.fromkeys(key for row in rows for key in row))
        with csv_path.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        metadata = {
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "config": config,
            "environment": environment_snapshot(),
        }
        metadata_path.write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8")
        logger.info("Saved benchmark results to {} and {}", csv_path, metadata_path)
        return csv_path, metadata_path

    @staticmethod
    def _load_source(source: Path, max_frames: int) -> list[np.ndarray]:
        """Load a deterministic, bounded sample from a folder/file or video."""
        images = list_images(source)
        if images:
            frames: list[np.ndarray] = []
            for image_path in images[:max_frames]:
                image = cv2.imread(str(image_path))
                if image is None:
                    logger.warning("Skipping unreadable image {}", image_path)
                    continue
                frames.append(image)
            return frames
        if not source.is_file():
            return []
        capture = cv2.VideoCapture(str(source))
        if not capture.isOpened():
            raise OSError(f"Unable to open video source: {source}")
        frames = []
        try:
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                frames.append(frame)
                if len(frames) >= max_frames:
                    break
        finally:
            capture.release()
        return frames

    @staticmethod
    def _export_onnx(model_path: Path, imgsz: int) -> Path:
        from yolo_rt.export import export_onnx

        return export_onnx(model_path, imgsz=imgsz)

    @staticmethod
    def _parameter_count(detector: Detector) -> float | None:
        try:
            model = detector.model.model
            parameter_count = sum(int(parameter.numel()) for parameter in model.parameters())
            return float(parameter_count / 1_000_000)
        except (AttributeError, RuntimeError):
            return None

    @staticmethod
    def _gflops(detector: Detector, imgsz: int) -> float | None:
        try:
            info = detector.model.info(verbose=False)
            if isinstance(info, (tuple, list)) and len(info) > 3:
                value = info[3]
                if isinstance(value, (int, float)):
                    return float(value)
        except (AttributeError, TypeError, ValueError, RuntimeError):
            logger.debug("Model FLOPs metadata is unavailable")
        return None

    @staticmethod
    def _validate(
        detector: Detector,
        dataset_yaml: str | Path,
        config: InferenceConfig,
    ) -> float | None:
        result = detector.model.val(
            data=str(dataset_yaml),
            imgsz=config.imgsz,
            device=resolve_device(config.device),
            verbose=False,
        )
        box_metrics = getattr(result, "box", None)
        metric = getattr(box_metrics, "map", None)
        return float(metric) if metric is not None else None


def environment_snapshot() -> dict[str, Any]:
    """Capture runtime, package, GPU, and CUDA details for reproducibility."""
    packages = (
        "ultralytics",
        "torch",
        "streamlit",
        "streamlit-webrtc",
        "opencv-python-headless",
        "numpy",
        "pandas",
        "plotly",
        "pydantic",
        "loguru",
    )
    versions: dict[str, str | None] = {}
    for package in packages:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    gpu_name: str | None = None
    cuda_version: str | None = None
    try:
        import torch

        cuda_version = torch.version.cuda
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
    except ImportError:
        pass
    try:
        git_commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
            timeout=3,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        git_commit = None
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "gpu": gpu_name,
        "cuda": cuda_version,
        "packages": versions,
        "git_commit": git_commit,
    }
