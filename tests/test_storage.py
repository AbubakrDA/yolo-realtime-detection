"""SQLite API query-store CRUD and ingest tests."""

from pathlib import Path

from yolo_rt.iot.storage import SQLiteStore


def test_store_devices_events_rules_models_and_acks(tmp_path: Path) -> None:
    store = SQLiteStore(tmp_path / "iot.sqlite")
    store.ingest_device(
        "lab",
        "edge-1",
        "online",
        "2026-01-01T00:00:00+00:00",
        {"cpu_percent": 20},
    )
    event = {
        "message_id": "event-1",
        "site": "lab",
        "device_id": "edge-1",
        "camera_id": "cam-1",
        "event_type": "zone_intrusion",
        "rule_id": "zone",
    }
    store.ingest_message("events", event, "2026-01-01T00:00:01+00:00", 12.5, 120)
    detection = {**event, "message_id": "detection-1"}
    store.ingest_message("detections", detection, "2026-01-01T00:00:02+00:00", 20.0, 240)
    store.upsert_rule("zone", {"id": "zone", "enabled": True})
    store.upsert_rule("zone", {"id": "zone", "enabled": False})
    store.upsert_model("yolo26n.pt", "pt", "weights/yolo26n.pt", {"imgsz": 640})
    store.upsert_command_ack("cmd-1", "edge-1", "success", {"message": "done"})

    assert store.list_devices()[0]["payload"]["cpu_percent"] == 20
    assert store.get_device("edge-1")["status"] == "online"
    assert store.list_events(device_id="edge-1", camera_id="cam-1")[0]["e2e_latency_ms"] == 12.5
    assert store.list_events(event_type="not-a-type") == []
    assert store.list_detections()[0]["payload_bytes"] == 240
    assert store.list_rules()[0]["enabled"] is False
    assert store.delete_rule("zone") is True
    assert store.delete_rule("zone") is False
    assert store.list_models()[0]["metadata"]["imgsz"] == 640
    assert store.list_commands(device_id="edge-1")[0]["ack"]["message"] == "done"


def test_store_rejects_unknown_message_table(tmp_path: Path) -> None:
    store = SQLiteStore(tmp_path / "iot.sqlite")
    try:
        store.ingest_message("devices", {}, "now", None, 1)
    except ValueError as error:
        assert "Unsupported" in str(error)
    else:
        raise AssertionError("unsupported message table should fail")
