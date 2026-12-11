"""Detection serialization and video writing tests."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from yolo_rt.detector import Detection
from yolo_rt.export import (
    detection_records,
    write_detections_csv,
    write_detections_json,
    write_video,
)


def test_detection_records_and_csv_json(tmp_path: Path) -> None:
    detections = [Detection((1, 2, 3, 4), 0.75, 0, 9)]
    records = detection_records([(2, 0.1, detections, {0: "person"})])

    assert records[0]["class"] == "person"
    csv_path = write_detections_csv(records, tmp_path / "detections.csv")
    json_path = write_detections_json(records, tmp_path / "detections.json")
    with csv_path.open(encoding="utf-8") as file:
        assert next(csv.DictReader(file))["track_id"] == "9"
    assert json.loads(json_path.read_text(encoding="utf-8"))[0]["frame"] == 2


def test_write_video_encodes_frames(tmp_path: Path) -> None:
    path = write_video([np.zeros((24, 32, 3), dtype=np.uint8)], tmp_path / "out.mp4", 10)
    assert path.is_file()
    capture = __import__("cv2").VideoCapture(str(path))
    ok, frame = capture.read()
    capture.release()
    assert ok
    assert frame.shape[:2] == (24, 32)


def test_write_video_validates_inputs(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no frames"):
        write_video([], tmp_path / "empty.mp4", 25)
    with pytest.raises(ValueError, match="fps"):
        write_video([np.zeros((2, 2, 3), dtype=np.uint8)], tmp_path / "bad.mp4", 0)
