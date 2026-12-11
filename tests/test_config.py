"""Settings loading and validation tests."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from yolo_rt.config import InferenceConfig, load_settings


def test_loads_yaml_defaults_and_environment_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    yaml_path = tmp_path / "settings.yaml"
    yaml_path.write_text(
        "title: Test app\ninference:\n  confidence: 0.4\n  imgsz: 512\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("YOLO_RT_INFERENCE__CONFIDENCE", "0.7")

    settings = load_settings(yaml_path)

    assert settings.title == "Test app"
    assert settings.inference.confidence == 0.7
    assert settings.inference.imgsz == 512


def test_missing_yaml_is_reported(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_settings(tmp_path / "missing.yaml")


def test_config_rejects_invalid_confidence() -> None:
    with pytest.raises(ValidationError):
        InferenceConfig(confidence=1.5)
