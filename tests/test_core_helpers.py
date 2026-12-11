"""Focused tests for core utilities, annotation, tracking, and benchmarks."""

import json
from pathlib import Path

import av
import cv2
import numpy as np
import pytest

from yolo_rt.annotator import annotate_frame, class_counts
from yolo_rt.benchmark import BenchmarkRunner
from yolo_rt.config import InferenceConfig
from yolo_rt.detector import Detector
from yolo_rt.tracking import tracker_config_path, unique_track_counts
from yolo_rt.utils import (
    ensure_nonempty,
    list_images,
    resolve_device,
    resolve_stream_source,
    set_seed,
)
from yolo_rt.video_processor import VideoProcessor


def test_annotation_counts_and_tracker_helpers(tiny_image: np.ndarray, fake_yolo) -> None:
    detections = Detector("yolo26n.pt", fake_yolo).predict(tiny_image)
    annotated = annotate_frame(tiny_image, detections, fake_yolo.names, fps=24.0, latency_ms=5.0)

    assert annotated.shape == tiny_image.shape
    assert class_counts(detections, fake_yolo.names) == {"bicycle": 1}
    assert unique_track_counts(detections, fake_yolo.names) == {"bicycle": 1}
    assert tracker_config_path("bytetrack").name == "bytetrack.yaml"
    with pytest.raises(ValueError, match="Unsupported"):
        tracker_config_path("unknown")


def test_core_utilities(tmp_path: Path, tiny_image: np.ndarray) -> None:
    image_path = tmp_path / "sample.png"
    assert cv2.imwrite(str(image_path), tiny_image)
    assert list_images(tmp_path) == [image_path]
    assert list_images(tmp_path / "missing") == []
    assert resolve_device("cpu") == "cpu"
    assert resolve_stream_source("rtsp://camera.example/live") == "rtsp://camera.example/live"
    with pytest.raises(ValueError, match="Stream URL"):
        resolve_stream_source("file:///etc/passwd")
    set_seed(11)
    ensure_nonempty([1], "empty")
    with pytest.raises(ValueError, match="empty"):
        ensure_nonempty([], "empty")


def test_video_processor_emits_annotated_frame_and_analytics(
    tiny_image: np.ndarray, fake_yolo
) -> None:
    detector = Detector("yolo26n.pt", fake_yolo)
    processor = VideoProcessor(detector, InferenceConfig())
    frame = av.VideoFrame.from_ndarray(tiny_image, format="bgr24")

    result = processor.recv(frame)
    detections, history, latency, exported_frames = processor.analytics_snapshot()

    assert result.to_ndarray(format="bgr24").shape == tiny_image.shape
    assert len(detections) == 1
    assert len(history) == 1
    assert latency >= 0
    assert exported_frames[0][0] == 0


def test_benchmark_runner_and_manifest(
    tmp_path: Path,
    tiny_image: np.ndarray,
    fake_yolo,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    image_path = tmp_path / "sample.png"
    cv2.imwrite(str(image_path), tiny_image)
    real_detector = Detector
    monkeypatch.setattr(
        "yolo_rt.benchmark.Detector",
        lambda model_path: real_detector(model_path, model=fake_yolo),
    )
    runner = BenchmarkRunner(warmup_runs=1, timed_runs=2, seed=3)

    row = runner.run("yolo26n.pt", image_path, InferenceConfig())
    csv_path, manifest_path = runner.save([row], tmp_path / "results", {"seed": 3})

    assert row["timed_runs"] == 2
    assert row["fps"] > 0
    assert row["gflops"] == pytest.approx(4.2)
    assert csv_path.exists()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["config"]["seed"] == 3
    assert "python" in manifest["environment"]


def test_benchmark_rejects_bad_formats_and_empty_results(tmp_path: Path) -> None:
    runner = BenchmarkRunner(warmup_runs=0, timed_runs=1)
    with pytest.raises(ValueError, match="Unsupported"):
        runner.run("model.pt", tmp_path, InferenceConfig(), model_format="tflite")
    with pytest.raises(ValueError, match="empty"):
        runner.save([], tmp_path, {})
