"""Typed configuration loading for the YOLO detection application."""

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class InferenceConfig(BaseModel):
    """Parameters shared by image, video, and webcam inference."""

    model_config = ConfigDict(extra="forbid")

    model_path: str = "yolo26n.pt"
    confidence: float = Field(default=0.25, ge=0.0, le=1.0)
    iou: float = Field(default=0.45, ge=0.0, le=1.0)
    imgsz: int = Field(default=640, ge=32)
    device: Literal["auto", "cpu", "cuda", "mps"] = "auto"
    classes: list[int] | None = None
    max_det: int = Field(default=300, ge=1)
    half: bool = False
    tracking: bool = False
    tracker: Literal["bytetrack", "botsort"] = "bytetrack"


class BenchmarkConfig(BaseModel):
    """Deterministic benchmark execution and output settings."""

    model_config = ConfigDict(extra="forbid")

    warmup_runs: int = Field(default=5, ge=0)
    timed_runs: int = Field(default=100, ge=1)
    seed: int = 42
    output_dir: Path = Path("results/benchmarks")


class AppSettings(BaseSettings):
    """Application configuration loaded from YAML with environment overrides."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="YOLO_RT_",
        env_nested_delimiter="__",
        extra="ignore",
        validate_default=True,
    )

    title: str = "YOLO Real-Time Detection"
    host: str = "0.0.0.0"
    port: int = Field(default=8501, ge=1, le=65535)
    max_upload_mb: int = Field(default=500, ge=1)
    seed: int = 42
    default_model: str = "yolo26n.pt"
    inference: InferenceConfig = Field(default_factory=InferenceConfig)
    benchmark: BenchmarkConfig = Field(default_factory=BenchmarkConfig)


def load_settings(config_path: str | Path = "configs/default.yaml") -> AppSettings:
    """Load YAML defaults, then apply ``YOLO_RT_*`` environment overrides.

    Args:
        config_path: YAML settings file. A missing file is reported instead of
            silently falling back to defaults.

    Returns:
        Validated application settings.
    """
    path = Path(config_path)
    with path.open("r", encoding="utf-8") as config_file:
        raw_config = yaml.safe_load(config_file) or {}
    if not isinstance(raw_config, dict):
        raise ValueError(f"Configuration root must be a mapping: {path}")
    environment_settings = AppSettings()
    for field_name in environment_settings.model_fields_set:
        environment_value = getattr(environment_settings, field_name)
        if field_name in {"inference", "benchmark"} and field_name in raw_config:
            nested_config = raw_config[field_name]
            nested_fields = environment_value.model_fields_set
            nested_config.update(
                {
                    nested_name: getattr(environment_value, nested_name)
                    for nested_name in nested_fields
                }
            )
        else:
            raw_config[field_name] = environment_value
    return AppSettings(**raw_config)
