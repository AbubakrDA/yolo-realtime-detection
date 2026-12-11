"""MQTT schema validation and topic contract tests."""

from datetime import UTC, datetime, timedelta

import pytest
from pydantic import ValidationError

from yolo_rt.iot.schemas import (
    Command,
    CommandAck,
    DetectionItem,
    DetectionMessage,
    EdgeEvent,
    Heartbeat,
    RuleDefinition,
    mqtt_topic,
)


def _detection_message(**overrides) -> DetectionMessage:
    now = datetime.now(UTC)
    values = {
        "site": "lab",
        "device_id": "edge-1",
        "camera_id": "cam-1",
        "frame_id": 4,
        "capture_timestamp": now - timedelta(milliseconds=10),
        "inference_started_at": now - timedelta(milliseconds=8),
        "inference_finished_at": now - timedelta(milliseconds=2),
        "timestamp": now,
        "model_version": "yolo26n.pt",
        "frame_width": 640,
        "frame_height": 480,
        "detections": [
            DetectionItem(
                class_id=0,
                class_name="person",
                confidence=0.9,
                bbox_xyxy=(1, 2, 20, 40),
                track_id=8,
            )
        ],
    }
    values.update(overrides)
    return DetectionMessage(**values)


def test_detection_schema_round_trip_and_compact_payload() -> None:
    message = _detection_message()
    payload = message.model_dump(mode="json")

    assert DetectionMessage.model_validate(payload).message_id == message.message_id
    assert "image" not in payload
    assert payload["detections"][0]["track_id"] == 8


def test_message_timestamp_order_is_checked() -> None:
    now = datetime.now(UTC)
    with pytest.raises(ValidationError, match="must not precede"):
        _detection_message(
            inference_started_at=now,
            inference_finished_at=now - timedelta(seconds=1),
        )


def test_topic_names_and_topic_validation() -> None:
    assert mqtt_topic("site", "edge-1", "detections", "cam-1") == (
        "vision/site/edge-1/cam-1/detections"
    )
    assert mqtt_topic("site", "edge-1", "cmd/ack") == "vision/site/edge-1/cmd/ack"
    with pytest.raises(ValueError):
        mqtt_topic("site/invalid", "edge-1", "status")
    with pytest.raises(ValueError):
        mqtt_topic("site", "edge-1", "events")


def test_heartbeat_event_command_and_rule_schemas() -> None:
    now = datetime.now(UTC)
    heartbeat = Heartbeat(
        site="lab",
        device_id="edge-1",
        uptime_seconds=3,
        cpu_percent=10,
        ram_used_mb=100,
        ram_percent=15,
        fps=4,
        model_version="yolo26n.pt",
    )
    event = EdgeEvent(
        site="lab",
        device_id="edge-1",
        camera_id="cam-1",
        event_type="intrusion",
        rule_id="zone-1",
        capture_timestamp=now,
    )
    command = Command(command="set_inference", parameters={"confidence": 0.4})
    ack = CommandAck(
        command_id=command.command_id, device_id="edge-1", status="success", message="ok"
    )
    polygon_rule = RuleDefinition(
        id="intrusion",
        name="Intrusion",
        type="zone_intrusion",
        polygon=[(0, 0), (10, 0), (10, 10)],
    )

    assert heartbeat.status == "online"
    assert event.severity == "warning"
    assert ack.command_id == command.command_id
    assert polygon_rule.polygon is not None
    with pytest.raises(ValidationError, match="line_crossing"):
        RuleDefinition(id="line", name="Line", type="line_crossing")
