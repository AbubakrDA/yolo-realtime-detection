"""Detector behavior tests using a synthetic image and mocked YOLO model."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from yolo_rt.config import InferenceConfig
from yolo_rt.detector import Detector


def test_predict_parses_results_and_uses_config(tiny_image: np.ndarray, fake_yolo) -> None:
    detector = Detector("yolo26n.pt", model=fake_yolo)
    config = InferenceConfig(confidence=0.4, iou=0.6, imgsz=320, classes=[1])

    detections = detector.predict(tiny_image, config)

    assert detections[0].xyxy == (10.0, 20.0, 40.0, 60.0)
    assert detections[0].confidence == pytest.approx(0.9)
    assert detections[0].class_id == 1
    assert detections[0].track_id == 7
    call_name, kwargs = fake_yolo.calls[0]
    assert call_name == "predict"
    assert kwargs["conf"] == 0.4
    assert kwargs["classes"] == [1]


def test_track_persists_ids(tiny_image: np.ndarray, fake_yolo) -> None:
    detector = Detector("yolo26n.pt", model=fake_yolo)

    detections = detector.track(tiny_image, InferenceConfig(tracking=True))

    assert detections[0].track_id == 7
    assert fake_yolo.calls[0][0] == "track"
    assert fake_yolo.calls[0][1]["persist"] is True


@pytest.mark.parametrize("image", [np.zeros((0, 0, 3)), np.zeros((10, 10, 1, 1))])
def test_rejects_invalid_image(image: np.ndarray, fake_yolo) -> None:
    with pytest.raises(ValueError, match="non-empty"):
        Detector("yolo26n.pt", model=fake_yolo).predict(image)


def test_missing_weights_reports_path(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail_load(model_path: str) -> None:
        raise ValueError(f"invalid model: {model_path}")

    detector = Detector("bad-weights.pt")
    monkeypatch.setitem(sys.modules, "ultralytics", SimpleNamespace(YOLO=fail_load))
    with pytest.raises(RuntimeError, match="bad-weights.pt"):
        _ = detector.model


def test_prefers_downloaded_weights_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_yolo
) -> None:
    monkeypatch.chdir(tmp_path)
    weights = tmp_path / "weights"
    weights.mkdir()
    (weights / "yolo26n.pt").write_bytes(b"mock weights")

    detector = Detector("yolo26n.pt", model=fake_yolo)

    assert detector.model_path == str(Path("weights") / "yolo26n.pt")
