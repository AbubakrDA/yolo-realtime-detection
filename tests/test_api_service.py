"""FastAPI authentication and REST route contract tests."""

from fastapi.testclient import TestClient
from services.api import dependencies
from services.api.main import app

from yolo_rt.iot.schemas import RuleDefinition
from yolo_rt.iot.storage import SQLiteStore


def test_api_auth_devices_rules_models_and_commands(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("API_KEY", "test-api-key")
    monkeypatch.setattr(dependencies, "_store", SQLiteStore(tmp_path / "api.sqlite"))
    monkeypatch.setattr(
        "services.api.routers.commands.publish_command",
        lambda site, device_id, command: 42,
    )
    client = TestClient(app)

    assert client.get("/devices").status_code == 401
    headers = {"X-API-Key": "test-api-key"}
    assert client.get("/devices", headers=headers).json() == []
    rule = RuleDefinition(
        id="zone",
        name="Zone",
        type="zone_intrusion",
        polygon=[(0, 0), (10, 0), (10, 10)],
    )
    assert (
        client.post("/rules", headers=headers, json=rule.model_dump(mode="json")).status_code == 201
    )
    assert client.get("/rules", headers=headers).json()[0]["id"] == "zone"
    model = {"name": "yolo26n.pt", "format": "pt", "metadata": {"size": "n"}}
    assert client.post("/models", headers=headers, json=model).json()["name"] == "yolo26n.pt"
    command = client.post(
        "/commands/edge-1",
        headers=headers,
        json={"command": "restart_pipeline", "parameters": {}},
    )
    assert command.status_code == 202
    assert command.json()["mqtt_message_id"] == 42
    assert client.get("/commands", headers=headers).status_code == 200
    assert client.delete("/rules/zone", headers=headers).status_code == 204
    assert client.get("/health").json() == {"status": "ok"}


def test_predict_rejects_non_image_payload(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("API_KEY", "test-api-key")
    monkeypatch.setattr(dependencies, "_store", SQLiteStore(tmp_path / "api.sqlite"))
    client = TestClient(app)

    response = client.post(
        "/predict",
        headers={"X-API-Key": "test-api-key"},
        files={"image": ("bad.jpg", b"not an image", "image/jpeg")},
    )

    assert response.status_code == 415
