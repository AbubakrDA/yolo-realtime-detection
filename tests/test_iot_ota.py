"""OTA allow-list, validation, and callback tests."""

from pathlib import Path

from yolo_rt.config import InferenceConfig
from yolo_rt.detector import Detector
from yolo_rt.iot.ota import OTACommandHandler
from yolo_rt.iot.rules import RulesEngine


def _handler(tmp_path: Path) -> OTACommandHandler:
    return OTACommandHandler(
        device_id="edge-1",
        config=InferenceConfig(),
        detector=Detector("yolo26n.pt", model=object()),
        rules_engine=RulesEngine(),
        weights_dir=tmp_path / "weights",
        restart_callback=lambda: None,
        reload_rules_callback=RulesEngine,
    )


def test_set_inference_is_validated_and_acked(tmp_path: Path) -> None:
    handler = _handler(tmp_path)
    success = handler.handle(
        {
            "command": "set_inference",
            "parameters": {"confidence": 0.6, "imgsz": 512},
        }
    )
    invalid = handler.handle(
        {
            "command": "set_inference",
            "parameters": {"confidence": 9.0},
        }
    )

    assert success.status == "success"
    assert handler.config.confidence == 0.6
    assert invalid.status == "error"
    assert handler.config.confidence == 0.6


def test_reload_rules_and_restart_are_allow_listed(tmp_path: Path) -> None:
    handler = _handler(tmp_path)
    handler.restart_callback = lambda: None
    rule = {
        "id": "zone",
        "name": "Zone",
        "type": "zone_intrusion",
        "polygon": [[0, 0], [10, 0], [10, 10]],
    }

    reload_ack = handler.handle({"command": "reload_rules", "parameters": {"rules": [rule]}})
    restart_ack = handler.handle({"command": "restart_pipeline", "parameters": {}})
    unknown_parameter = handler.handle(
        {"command": "restart_pipeline", "parameters": {"arbitrary": True}}
    )
    invalid_command = handler.handle({"command": "run_shell", "parameters": {}})

    assert reload_ack.status == "success"
    assert list(handler.rules_engine.rules) == ["zone"]
    assert restart_ack.status == "success"
    assert unknown_parameter.status == "error"
    assert invalid_command.status == "error"


def test_weight_download_requires_https_and_explicit_hosts(tmp_path: Path) -> None:
    handler = _handler(tmp_path)
    ack = handler.handle(
        {
            "command": "download_weights",
            "parameters": {
                "url": "http://weights.example/model.pt",
                "sha256": "0" * 64,
                "filename": "model.pt",
            },
        }
    )
    assert ack.status == "error"
    assert "HTTPS" in ack.message
