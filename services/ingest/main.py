"""MQTT subscriber that indexes IoT messages in SQLite and optionally InfluxDB."""

import json
import os
import signal
import threading
from datetime import UTC, datetime
from typing import Any

from loguru import logger
from pydantic import ValidationError

from yolo_rt.iot.mqtt_client import MQTTClient
from yolo_rt.iot.research import ResearchRecorder, capture_latency_ms
from yolo_rt.iot.schemas import (
    CommandAck,
    DetectionMessage,
    EdgeEvent,
    Heartbeat,
    OfflineStatus,
)
from yolo_rt.iot.storage import SQLiteStore


class IngestService:
    """Validate MQTT envelopes, retain queryable metadata, and write Influx points."""

    def __init__(
        self,
        mqtt_host: str | None = None,
        mqtt_port: int | None = None,
        database_path: str | None = None,
    ) -> None:
        self.host = mqtt_host or os.getenv("MQTT_HOST", "mosquitto")
        self.port = mqtt_port or int(os.getenv("MQTT_PORT", "1883"))
        self.store = SQLiteStore(
            database_path or os.getenv("IOT_SQLITE_PATH", "results/iot/events.sqlite")
        )
        self.recorder = ResearchRecorder(os.getenv("IOT_RESEARCH_CSV", "results/iot/research.csv"))
        self._stop = threading.Event()
        self._last_capture: dict[tuple[str, str], datetime] = {}
        self._influx = self._create_influx_client()
        self.mqtt = MQTTClient(
            self.host,
            self.port,
            client_id=f"vision-ingest-{os.getenv('HOSTNAME', 'local')}",
            username=os.getenv("MQTT_USERNAME"),
            password=os.getenv("MQTT_PASSWORD"),
            tls=os.getenv("MQTT_TLS", "false").lower() == "true",
            ca_certs=os.getenv("MQTT_CA_CERTS"),
        )

    def run(self) -> None:
        """Connect to the broker and block until termination is requested."""
        self._connect_with_retry()
        logger.info("Ingest listening on MQTT broker {}:{}", self.host, self.port)
        try:
            while not self._stop.wait(1):
                if not self.mqtt.connected:
                    self._connect_with_retry()
        finally:
            self.mqtt.disconnect()
            if self._influx is not None:
                self._influx.close()

    def stop(self) -> None:
        """Request a graceful service shutdown."""
        self._stop.set()

    def handle_message(self, topic: str, payload_bytes: bytes) -> None:
        """Validate and route a single broker message."""
        parts = topic.split("/")
        if len(parts) < 4 or parts[0] != "vision":
            logger.warning("Ignoring malformed MQTT topic {}", topic)
            return
        _, site, device_id, *suffix = parts
        received = datetime.now(UTC)
        try:
            payload = json.loads(payload_bytes)
            if not isinstance(payload, dict):
                raise ValueError("MQTT payload must be a JSON object")
            if suffix == ["status"]:
                if payload.get("status") == "offline":
                    status = OfflineStatus.model_validate(payload)
                    if status.device_id != device_id:
                        raise ValueError("Offline status device_id does not match MQTT topic")
                    self.store.ingest_device(
                        site, device_id, status.status, received.isoformat(), payload
                    )
                    self._write_influx("status", payload, received)
                else:
                    heartbeat = Heartbeat.model_validate(payload)
                    self._validate_identity(heartbeat.site, heartbeat.device_id, site, device_id)
                    self.store.ingest_device(
                        site, device_id, heartbeat.status, received.isoformat(), payload
                    )
                    self._write_influx("status", payload, received)
                return
            if len(suffix) == 2 and suffix[1] == "detections":
                message = DetectionMessage.model_validate(payload)
                self._validate_identity(
                    message.site, message.device_id, site, device_id, message.camera_id, suffix[0]
                )
                latency = capture_latency_ms(message.capture_timestamp, received)
                self.store.ingest_message(
                    "detections",
                    payload,
                    received.isoformat(),
                    latency,
                    len(payload_bytes),
                )
                self.recorder.record(
                    site,
                    device_id,
                    message.camera_id,
                    latency,
                    metadata_bytes=len(payload_bytes),
                    raw_frame_baseline_bytes=self._raw_frame_baseline(payload),
                    energy_j_per_inference=message.edge_energy_j,
                    frame_interval_seconds=self._capture_interval(message),
                )
                self._write_influx(
                    "detections",
                    {**payload, "e2e_latency_ms": latency, "payload_bytes": len(payload_bytes)},
                    received,
                )
                return
            if len(suffix) == 2 and suffix[1] == "events":
                message = EdgeEvent.model_validate(payload)
                self._validate_identity(
                    message.site, message.device_id, site, device_id, message.camera_id, suffix[0]
                )
                latency = capture_latency_ms(message.capture_timestamp, received)
                self.store.ingest_message(
                    "events", payload, received.isoformat(), latency, len(payload_bytes)
                )
                self._write_influx(
                    "events",
                    {**payload, "e2e_latency_ms": latency, "payload_bytes": len(payload_bytes)},
                    received,
                )
                return
            if suffix == ["cmd", "ack"]:
                ack = CommandAck.model_validate(payload)
                if ack.device_id != device_id:
                    raise ValueError("Command ack device_id does not match MQTT topic")
                self.store.upsert_command_ack(
                    ack.command_id,
                    ack.device_id,
                    ack.status,
                    ack.model_dump(mode="json"),
                )
                return
            logger.debug("Ignoring unsupported MQTT topic {}", topic)
        except (json.JSONDecodeError, KeyError, TypeError, ValueError, ValidationError):
            logger.exception("Rejected invalid MQTT message on {}", topic)

    def _connect_with_retry(self) -> None:
        while not self._stop.is_set():
            try:
                self.mqtt.connect(timeout=5)
                self.mqtt.subscribe("vision/#", self.handle_message, qos=1)
                return
            except (OSError, ConnectionError, TimeoutError):
                logger.warning("MQTT unavailable; retrying ingest connection in 3 seconds")
                self._stop.wait(3)

    @staticmethod
    def _raw_frame_baseline(payload: dict[str, Any]) -> int:
        width = int(payload.get("frame_width", 640))
        height = int(payload.get("frame_height", 480))
        return max(width, 1) * max(height, 1) * 3

    @staticmethod
    def _create_influx_client() -> Any | None:
        url = os.getenv("INFLUX_URL")
        if not url:
            logger.info("INFLUX_URL unset; using the SQLite local store")
            return None
        token = os.getenv("INFLUX_TOKEN")
        org = os.getenv("INFLUX_ORG")
        bucket = os.getenv("INFLUX_BUCKET")
        if not token or not org or not bucket:
            raise ValueError("INFLUX_TOKEN, INFLUX_ORG, and INFLUX_BUCKET are required")
        try:
            from influxdb_client import InfluxDBClient, Point, WritePrecision
            from influxdb_client.client.write_api import SYNCHRONOUS
        except ImportError as error:
            raise RuntimeError(
                "InfluxDB support requires the [server] optional dependencies"
            ) from error
        client = InfluxDBClient(url=url, token=token, org=org)
        return {
            "client": client,
            "write_api": client.write_api(write_options=SYNCHRONOUS),
            "Point": Point,
            "WritePrecision": WritePrecision,
            "org": org,
            "bucket": bucket,
        }

    def _write_influx(self, measurement: str, payload: dict[str, Any], timestamp: datetime) -> None:
        if self._influx is None:
            return
        point_class = self._influx["Point"]
        point = (
            point_class(measurement)
            .tag("site", str(payload.get("site", "unknown")))
            .tag("device_id", str(payload.get("device_id", "unknown")))
            .tag("camera_id", str(payload.get("camera_id", "device")))
            .field("payload_json", json.dumps(payload, separators=(",", ":")))
            .time(timestamp, self._influx["WritePrecision"].NS)
        )
        for field in (
            "e2e_latency_ms",
            "payload_bytes",
            "edge_energy_j",
            "cpu_percent",
            "fps",
            "ram_percent",
        ):
            value = payload.get(field)
            if isinstance(value, (int, float)):
                point.field(field, float(value))
        self._influx["write_api"].write(
            bucket=self._influx["bucket"], org=self._influx["org"], record=point
        )

    def _capture_interval(self, message: DetectionMessage) -> float | None:
        key = (message.device_id, message.camera_id)
        previous = self._last_capture.get(key)
        self._last_capture[key] = message.capture_timestamp
        if previous is None:
            return None
        return max(0.0, (message.capture_timestamp - previous).total_seconds())

    @staticmethod
    def _validate_identity(
        payload_site: str,
        payload_device: str,
        topic_site: str,
        topic_device: str,
        payload_camera: str | None = None,
        topic_camera: str | None = None,
    ) -> None:
        """Ensure message identities agree with their routing topic."""
        if (payload_site, payload_device) != (topic_site, topic_device):
            raise ValueError("Message site/device identity does not match MQTT topic")
        if payload_camera is not None and payload_camera != topic_camera:
            raise ValueError("Message camera_id does not match MQTT topic")


def main() -> None:
    """Install process signal handlers and start the subscriber."""
    service = IngestService()
    for signum in (signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, lambda *_: service.stop())
    service.run()


if __name__ == "__main__":
    main()
