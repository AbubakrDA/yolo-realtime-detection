"""MQTT ingest routing into SQLite and research artifacts."""

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from services.ingest.main import IngestService

from yolo_rt.iot.schemas import (
    CommandAck,
    DetectionItem,
    DetectionMessage,
    EdgeEvent,
    Heartbeat,
    OfflineStatus,
)


def test_ingest_routes_heartbeat_detections_events_and_command_ack(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("INFLUX_URL", raising=False)
    monkeypatch.setenv("IOT_RESEARCH_CSV", str(tmp_path / "research.csv"))
    service = IngestService(
        mqtt_host="127.0.0.1",
        database_path=str(tmp_path / "events.sqlite"),
    )
    now = datetime.now(UTC)
    heartbeat = Heartbeat(
        site="lab",
        device_id="edge-1",
        uptime_seconds=10,
        cpu_percent=10,
        ram_used_mb=100,
        ram_percent=12,
        fps=4,
        model_version="yolo26n.pt",
    )
    detection = DetectionMessage(
        site="lab",
        device_id="edge-1",
        camera_id="cam-1",
        frame_id=1,
        capture_timestamp=now - timedelta(milliseconds=30),
        inference_started_at=now - timedelta(milliseconds=20),
        inference_finished_at=now - timedelta(milliseconds=5),
        timestamp=now,
        model_version="yolo26n.pt",
        frame_width=320,
        frame_height=240,
        detections=[
            DetectionItem(
                class_id=0,
                class_name="person",
                confidence=0.8,
                bbox_xyxy=(1, 2, 20, 30),
            )
        ],
    )
    event = EdgeEvent(
        site="lab",
        device_id="edge-1",
        camera_id="cam-1",
        event_type="zone_intrusion",
        rule_id="zone",
        capture_timestamp=now,
    )
    for topic, message in (
        ("vision/lab/edge-1/status", heartbeat),
        ("vision/lab/edge-1/cam-1/detections", detection),
        ("vision/lab/edge-1/cam-1/events", event),
    ):
        service.handle_message(topic, message.model_dump_json().encode())
    service.handle_message(
        "vision/lab/edge-1/status",
        OfflineStatus(device_id="edge-1").model_dump_json().encode(),
    )
    ack = CommandAck(
        command_id="c1",
        device_id="edge-1",
        status="success",
        message="ok",
    )
    service.handle_message("vision/lab/edge-1/cmd/ack", ack.model_dump_json().encode())
    service.handle_message("not/a/topic", b"{}")
    service.handle_message("vision/lab/edge-1/cam-1/events", b"not-json")

    assert service.store.get_device("edge-1")["status"] == "offline"
    assert service.store.list_events()[0]["payload"]["rule_id"] == "zone"
    assert service.store.list_detections()[0]["payload"]["frame_width"] == 320
    assert service.store.list_commands()[0]["command_id"] == "c1"
    assert (tmp_path / "research.csv").is_file()
    service.mqtt.disconnect()


def test_ingest_rejects_identity_mismatch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("INFLUX_URL", raising=False)
    service = IngestService(database_path=str(tmp_path / "events.sqlite"))
    heartbeat = Heartbeat(
        site="other-site",
        device_id="edge-1",
        uptime_seconds=10,
        cpu_percent=10,
        ram_used_mb=100,
        ram_percent=12,
        fps=4,
        model_version="yolo26n.pt",
    )
    service.handle_message("vision/lab/edge-1/status", heartbeat.model_dump_json().encode())
    assert service.store.list_devices() == []


def test_influx_requires_all_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("INFLUX_URL", "http://influx.invalid")
    monkeypatch.delenv("INFLUX_TOKEN", raising=False)
    monkeypatch.delenv("INFLUX_ORG", raising=False)
    monkeypatch.delenv("INFLUX_BUCKET", raising=False)
    with pytest.raises(ValueError, match="INFLUX_TOKEN"):
        IngestService._create_influx_client()
