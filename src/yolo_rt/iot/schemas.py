"""Versioned Pydantic schemas used on the IoT MQTT API."""

import math
from datetime import UTC, datetime
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator


class IoTMessage(BaseModel):
    """Common envelope for edge-to-cloud messages."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["1.0"] = "1.0"
    message_id: str = Field(default_factory=lambda: str(uuid4()))
    site: str = Field(min_length=1, max_length=128)
    device_id: str = Field(min_length=1, max_length=128)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))


class DetectionItem(BaseModel):
    """One compact object observation; images are not carried in detections."""

    model_config = ConfigDict(extra="forbid")

    class_id: int = Field(ge=0)
    class_name: str = Field(min_length=1, max_length=128)
    confidence: float = Field(ge=0.0, le=1.0)
    bbox_xyxy: tuple[float, float, float, float]
    track_id: int | None = None

    @model_validator(mode="after")
    def validate_bbox(self) -> "DetectionItem":
        """Reject non-finite or inverted boxes before publishing/storing them."""
        x1, y1, x2, y2 = self.bbox_xyxy
        if not all(math.isfinite(value) for value in self.bbox_xyxy):
            raise ValueError("bbox_xyxy coordinates must be finite")
        if x2 <= x1 or y2 <= y1:
            raise ValueError("bbox_xyxy must have positive width and height")
        return self


class DetectionMessage(IoTMessage):
    """Per-frame, compact detection metadata message."""

    camera_id: str = Field(min_length=1, max_length=128)
    frame_id: int = Field(ge=0)
    capture_timestamp: datetime
    inference_started_at: datetime
    inference_finished_at: datetime
    model_version: str
    edge_energy_j: float | None = Field(default=None, ge=0)
    frame_width: int = Field(default=640, ge=1)
    frame_height: int = Field(default=480, ge=1)
    detections: list[DetectionItem] = Field(max_length=1000)

    @model_validator(mode="after")
    def validate_timestamps(self) -> "DetectionMessage":
        """Ensure monotonic timestamps for latency analysis."""
        if self.inference_finished_at < self.inference_started_at:
            raise ValueError("inference_finished_at must not precede inference_started_at")
        if self.capture_timestamp > self.timestamp:
            raise ValueError("capture_timestamp must not be after message timestamp")
        return self


class EdgeEvent(IoTMessage):
    """Rule-triggered event, optionally linking to a bounded JPEG snapshot."""

    camera_id: str = Field(min_length=1, max_length=128)
    event_type: str = Field(min_length=1, max_length=128)
    rule_id: str = Field(min_length=1, max_length=128)
    severity: Literal["info", "warning", "critical"] = "warning"
    track_id: int | None = None
    class_name: str | None = None
    details: dict[str, Any] = Field(default_factory=dict)
    capture_timestamp: datetime
    snapshot_jpeg_base64: str | None = Field(default=None, max_length=500_000)


class Heartbeat(IoTMessage):
    """Retained device health report."""

    status: Literal["online", "offline"] = "online"
    uptime_seconds: float = Field(ge=0)
    cpu_percent: float = Field(ge=0, le=100)
    gpu_percent: float | None = Field(default=None, ge=0, le=100)
    ram_used_mb: float = Field(ge=0)
    ram_percent: float = Field(ge=0, le=100)
    temperature_c: float | None = None
    fps: float = Field(ge=0)
    model_version: str
    cameras: list[str] = Field(default_factory=list)


class OfflineStatus(BaseModel):
    """Last-will payload used when an MQTT client disconnects unexpectedly."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["1.0"] = "1.0"
    status: Literal["offline"] = "offline"
    device_id: str = Field(min_length=1, max_length=128)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    reason: str = "connection_lost"


class Command(BaseModel):
    """Validated remote command envelope."""

    model_config = ConfigDict(extra="forbid")

    command_id: str = Field(default_factory=lambda: str(uuid4()))
    issued_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    command: Literal[
        "set_inference",
        "switch_model",
        "download_weights",
        "restart_pipeline",
        "reload_rules",
    ]
    parameters: dict[str, Any] = Field(default_factory=dict)


class CommandAck(BaseModel):
    """Command processing result published on the per-device acknowledgement topic."""

    model_config = ConfigDict(extra="forbid")

    command_id: str
    device_id: str
    status: Literal["success", "error"]
    message: str = Field(max_length=500)
    completed_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class ApiCommand(BaseModel):
    """Restricted API-side command request."""

    model_config = ConfigDict(extra="forbid")

    command: Literal[
        "set_inference",
        "switch_model",
        "download_weights",
        "restart_pipeline",
        "reload_rules",
    ]
    parameters: dict[str, Any] = Field(default_factory=dict)


class PredictResponse(BaseModel):
    """Cloud inference response, deliberately excluding image bytes."""

    model_version: str
    latency_ms: float = Field(ge=0)
    detections: list[DetectionItem]


class RuleDefinition(BaseModel):
    """Serializable rule entry stored by the API and edge agent."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1, max_length=128)
    name: str = Field(min_length=1, max_length=128)
    type: Literal["zone_intrusion", "line_crossing", "dwell_time", "class_count", "loitering"]
    enabled: bool = True
    camera_ids: list[str] = Field(default_factory=list)
    classes: list[str] = Field(default_factory=list)
    threshold: int = Field(default=1, ge=1)
    duration_seconds: float = Field(default=5, ge=0)
    cooldown_seconds: float = Field(default=10, ge=0)
    debounce_frames: int = Field(default=1, ge=1)
    polygon: list[tuple[float, float]] | None = None
    line: tuple[tuple[float, float], tuple[float, float]] | None = None
    severity: Literal["info", "warning", "critical"] = "warning"

    @model_validator(mode="after")
    def validate_geometry(self) -> "RuleDefinition":
        """Require suitable coordinates for spatial rules."""
        if self.type in {"zone_intrusion", "dwell_time", "loitering"} and (
            self.polygon is None or len(self.polygon) < 3
        ):
            raise ValueError(f"{self.type} requires a polygon with at least three points")
        if self.type == "line_crossing" and self.line is None:
            raise ValueError("line_crossing requires two line endpoints")
        return self


class DeviceProfile(BaseModel):
    """Edge export profile metadata."""

    name: str
    model: str
    format: Literal["onnx", "engine", "ncnn", "openvino"]
    imgsz: int = Field(ge=32)
    half: bool = False
    int8: bool = False


def mqtt_topic(site: str, device_id: str, channel: str, camera_id: str | None = None) -> str:
    """Build a validated topic path for a device message."""
    for label, value in (("site", site), ("device_id", device_id)):
        if not value or "/" in value or "+" in value or "#" in value:
            raise ValueError(f"Invalid MQTT {label}")
    if not channel or "+" in channel or "#" in channel:
        raise ValueError("Invalid MQTT channel")
    base = f"vision/{site}/{device_id}"
    if channel in {"cmd", "cmd/ack", "status"}:
        if camera_id is not None:
            raise ValueError(f"{channel} is a device-level channel")
        return f"{base}/{channel}"
    if channel not in {"detections", "events"}:
        raise ValueError(f"Unsupported MQTT channel '{channel}'")
    if not camera_id or any(char in camera_id for char in "/+#"):
        raise ValueError("camera_id is required and must be a single topic segment")
    return f"{base}/{camera_id}/{channel}"
