"""Edge camera, telemetry, config, research, and simulator tests."""

import asyncio
import csv
import threading
from datetime import UTC, datetime, timedelta
from pathlib import Path

import cv2
import numpy as np
import pytest
from scripts.simulate_devices import FrameFeeder

from yolo_rt.detector import Detection
from yolo_rt.edge.agent import EdgeAgent, EdgeSettings
from yolo_rt.edge.camera_sources import CameraSource, source_from_config
from yolo_rt.edge.health import import_power_csv, parse_tegrastats_line
from yolo_rt.iot.research import ResearchRecorder, capture_latency_ms
from yolo_rt.iot.schemas import CommandAck


class FakeCapture:
    """OpenCV capture test double."""

    def __init__(self, source, backend=None, opened=True):
        self.source = source
        self.opened = opened
        self.released = False

    def isOpened(self):
        return self.opened

    def read(self):
        return True, np.zeros((12, 16, 3), dtype=np.uint8)

    def release(self):
        self.released = True


def test_camera_source_opens_reads_and_releases(monkeypatch: pytest.MonkeyPatch) -> None:
    capture = FakeCapture(0)
    monkeypatch.setattr(cv2, "VideoCapture", lambda *args: capture)
    source = CameraSource("camera-1", 0)
    asyncio.run(source.open())
    frame = asyncio.run(source.read())
    asyncio.run(source.close())

    assert frame is not None
    assert frame.image.shape == (12, 16, 3)
    assert frame.captured_at_ns > 0
    assert capture.released


def test_camera_open_failure_and_config_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    capture = FakeCapture("bad", opened=False)
    monkeypatch.setattr(cv2, "VideoCapture", lambda *args: capture)
    with pytest.raises(OSError, match="Could not open"):
        asyncio.run(CameraSource("camera-1", "rtsp://bad").open())
    with pytest.raises(ValueError, match="id"):
        source_from_config({"source": 0})


def test_health_and_power_import_helpers(tmp_path: Path) -> None:
    power = parse_tegrastats_line("RAM 5/8GB GR3D_FREQ 37% VDD_IN 4200mW")
    assert power == {"power_mw": 4200.0, "gpu_percent": 37.0}
    path = tmp_path / "meter.csv"
    path.write_text("timestamp,watts\n2026-01-01T00:00:00Z,4.2\n", encoding="utf-8")
    assert import_power_csv(path)[0]["watts"] == "4.2"
    path.write_text("watts\n4.2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="timestamp"):
        import_power_csv(path)


def test_research_recorder_latency_and_power_import(tmp_path: Path) -> None:
    output = tmp_path / "iot" / "research.csv"
    recorder = ResearchRecorder(output)
    recorder.record("lab", "edge", "cam", 12.0, 100, 921600, 0.02)
    power_csv = tmp_path / "power.csv"
    power_csv.write_text("timestamp,watts\nnow,1.2\n", encoding="utf-8")

    assert recorder.import_power_csv(power_csv) == 1
    with output.open(encoding="utf-8", newline="") as file:
        row = next(csv.DictReader(file))
    assert row["metadata_bytes"] == "100"
    assert capture_latency_ms(datetime.now(UTC) - timedelta(seconds=1), datetime.now(UTC)) >= 900
    with pytest.raises(ValueError, match="timezone"):
        capture_latency_ms(datetime.now(), datetime.now())


def test_edge_settings_and_detection_serialization(tmp_path: Path) -> None:
    rules = tmp_path / "rules.yaml"
    rules.write_text("rules: []\n", encoding="utf-8")
    settings = EdgeSettings(
        device_id="edge-1",
        rules_path=rules,
        offline_db=tmp_path / "queue.sqlite",
        cameras=[{"id": "cam-1", "source": 0}],
    )
    agent = EdgeAgent(settings)
    serialized = agent._serialize_detections([Detection((1, 2, 3, 4), 0.8, 0)], {0: "person"})
    snapshot = agent._bounded_snapshot(np.zeros((24, 32, 3), dtype=np.uint8))

    assert serialized[0].class_name == "person"
    assert snapshot is not None
    assert len(snapshot) <= settings.alert_snapshot_max_bytes


def test_frame_feeder_generates_frames_without_video() -> None:
    feeder = FrameFeeder(None)
    frame, captured_at = feeder.next()
    feeder.close()
    assert frame.shape == (480, 640, 3)
    assert captured_at > 0


def test_remote_command_is_processed_off_mqtt_callback_thread(tmp_path: Path) -> None:
    rules = tmp_path / "rules.yaml"
    rules.write_text("rules: []\n", encoding="utf-8")
    settings = EdgeSettings(
        device_id="edge-1",
        rules_path=rules,
        offline_db=tmp_path / "queue.sqlite",
        cameras=[{"id": "cam-1", "source": 0}],
    )
    agent = EdgeAgent(settings)
    published: list[tuple[str, CommandAck, int]] = []
    published_event = threading.Event()

    class FakeMQTT:
        def publish(self, topic: str, payload: CommandAck, qos: int) -> None:
            published.append((topic, payload, qos))
            published_event.set()

    async def process_command() -> None:
        agent.mqtt = FakeMQTT()
        agent._loop = asyncio.get_running_loop()
        agent._command_lock = asyncio.Lock()
        command = b'{"command":"set_inference","parameters":{"confidence":0.4}}'
        agent._on_command("unused/topic", command)
        assert await asyncio.to_thread(published_event.wait, 3)

    asyncio.run(process_command())

    assert len(published) == 1
    assert published[0][1].status == "success"
    assert published[0][2] == 1
    assert agent._ota.config.confidence == 0.4
