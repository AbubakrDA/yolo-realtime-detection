"""Headless asyncio edge agent for multi-camera YOLO and MQTT telemetry."""

import asyncio
import base64
import os
import signal
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import cv2
import httpx
import yaml
from loguru import logger
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from yolo_rt.config import InferenceConfig
from yolo_rt.detector import Detection, Detector
from yolo_rt.edge.camera_sources import CameraSource, source_from_config
from yolo_rt.edge.health import health_snapshot, sample_tegrastats
from yolo_rt.edge.offline_buffer import OfflineBuffer
from yolo_rt.iot.mqtt_client import MQTTClient
from yolo_rt.iot.notifiers import NotifierManager
from yolo_rt.iot.ota import OTACommandHandler
from yolo_rt.iot.rules import RulesEngine
from yolo_rt.iot.schemas import (
    Command,
    CommandAck,
    DetectionItem,
    DetectionMessage,
    Heartbeat,
    OfflineStatus,
    mqtt_topic,
)
from yolo_rt.metrics import FPSMeter
from yolo_rt.tracking import tracker_config_path


class EdgeSettings(BaseModel):
    """Validated edge runtime settings loaded from ``configs/edge.yaml``."""

    model_config = ConfigDict(extra="forbid")

    site: str = "default"
    device_id: str = "edge-001"
    mqtt_host: str = "localhost"
    mqtt_port: int = Field(default=1883, ge=1, le=65535)
    mqtt_username: str | None = None
    mqtt_password: str | None = None
    mqtt_tls: bool = False
    mqtt_ca_certs: str | None = None
    model_path: str = "yolo26n.pt"
    inference: InferenceConfig = Field(default_factory=InferenceConfig)
    cameras: list[dict[str, Any]] = Field(min_length=1)
    rules_path: Path = Path("configs/rules.example.yaml")
    offline_db: Path = Path("results/iot/offline.sqlite")
    heartbeat_seconds: float = Field(default=10, gt=0)
    reconnect_seconds: float = Field(default=3, gt=0)
    alert_snapshot_max_bytes: int = Field(default=350_000, ge=1024, le=450_000)
    mode: Literal["edge-only", "cloud-offload", "hybrid"] = "edge-only"
    cloud_api_url: str | None = None
    cloud_api_key: str | None = None
    hybrid_confidence_threshold: float = Field(default=0.25, ge=0, le=1)
    max_frame_width: int = Field(default=1920, ge=32)

    @classmethod
    def from_yaml(cls, path: str | Path = "configs/edge.yaml") -> "EdgeSettings":
        """Read YAML with environment values overriding the MQTT credentials."""
        with Path(path).open("r", encoding="utf-8") as file:
            document = yaml.safe_load(file) or {}
        if not isinstance(document, dict):
            raise ValueError("Edge configuration root must be a mapping")
        for field_name, environment_name in (
            ("mqtt_host", "MQTT_HOST"),
            ("mqtt_port", "MQTT_PORT"),
            ("mqtt_username", "MQTT_USERNAME"),
            ("mqtt_password", "MQTT_PASSWORD"),
            ("mqtt_tls", "MQTT_TLS"),
            ("cloud_api_url", "API_URL"),
            ("cloud_api_key", "API_KEY"),
        ):
            if environment_name in os.environ:
                document[field_name] = os.environ[environment_name]
        return cls.model_validate(document)


class EdgeAgent:
    """Own camera workers, MQTT health/commands, durable event queue, and alerts."""

    def __init__(
        self,
        settings: EdgeSettings,
        notifiers: NotifierManager | None = None,
    ) -> None:
        self.settings = settings
        self.mqtt = MQTTClient(
            host=settings.mqtt_host,
            port=settings.mqtt_port,
            client_id=settings.device_id,
            username=settings.mqtt_username,
            password=settings.mqtt_password,
            tls=settings.mqtt_tls,
            ca_certs=settings.mqtt_ca_certs,
            lwt_topic=mqtt_topic(settings.site, settings.device_id, "status"),
            lwt_payload=OfflineStatus(device_id=settings.device_id).model_dump(mode="json"),
        )
        self.buffer = OfflineBuffer(settings.offline_db)
        self.rules = RulesEngine.from_yaml(settings.rules_path)
        self.notifiers = notifiers if notifiers is not None else NotifierManager.from_environment()
        self._stop = asyncio.Event()
        self._restart = asyncio.Event()
        self._started_at = time.monotonic()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._command_lock: asyncio.Lock | None = None
        self._model_path = settings.inference.model_path or settings.model_path
        self._detectors: dict[str, Detector] = {}
        self._camera_fps: dict[str, float] = {}
        self._power_mw: float | None = None
        self._camera_tasks: list[asyncio.Task[None]] = []
        self._command_tasks: set[asyncio.Task[None]] = set()
        self._mqtt_retry_at = 0.0
        self._ota = OTACommandHandler(
            device_id=settings.device_id,
            config=settings.inference,
            detector=Detector(self._model_path),
            rules_engine=self.rules,
            weights_dir="weights",
            allowed_download_hosts={
                host.strip()
                for host in os.getenv("OTA_ALLOWED_HOSTS", "").split(",")
                if host.strip()
            },
            restart_callback=self._request_restart,
            reload_rules_callback=lambda: RulesEngine.from_yaml(settings.rules_path),
        )

    async def run(self) -> None:
        """Run health, command, and camera tasks until a graceful stop."""
        loop = asyncio.get_running_loop()
        self._loop = loop
        self._command_lock = asyncio.Lock()
        for signum in (signal.SIGINT, signal.SIGTERM):
            try:
                loop.add_signal_handler(signum, self.stop)
            except (NotImplementedError, RuntimeError):
                signal.signal(signum, lambda *_: self.stop())
        self._connect_mqtt()
        command_topic = mqtt_topic(self.settings.site, self.settings.device_id, "cmd")
        self.mqtt.subscribe(command_topic, self._on_command)
        self._camera_tasks = [
            asyncio.create_task(self._camera_worker(camera), name=f"camera-{camera['id']}")
            for camera in self.settings.cameras
        ]
        heartbeat_task = asyncio.create_task(self._heartbeat_loop(), name="edge-heartbeat")
        replay_task = asyncio.create_task(self._replay_loop(), name="mqtt-offline-replay")
        try:
            while not self._stop.is_set():
                if self._restart.is_set():
                    self._restart.clear()
                    await self._restart_camera_tasks()
                await asyncio.sleep(0.25)
        finally:
            heartbeat_task.cancel()
            replay_task.cancel()
            for task in self._camera_tasks:
                task.cancel()
            await asyncio.gather(
                heartbeat_task, replay_task, *self._camera_tasks, return_exceptions=True
            )
            if self._command_tasks:
                _, pending = await asyncio.wait(self._command_tasks, timeout=5)
                for task in pending:
                    task.cancel()
                if pending:
                    await asyncio.gather(*pending, return_exceptions=True)
            for source_id in list(self._detectors):
                logger.debug("Stopping camera worker {}", source_id)
            await self._publish_offline()
            self.mqtt.disconnect()

    def stop(self) -> None:
        """Signal a graceful stop."""
        self._stop.set()

    async def _camera_worker(self, camera_config: dict[str, Any]) -> None:
        camera_id = str(camera_config["id"])
        backoff = self.settings.reconnect_seconds
        while not self._stop.is_set():
            source: CameraSource | None = None
            try:
                source = source_from_config(camera_config)
                await source.open()
                detector = self._detector_for(camera_id)
                meter = FPSMeter(window_size=30)
                frame_id = 0
                backoff = self.settings.reconnect_seconds
                while not self._stop.is_set():
                    captured = await source.read()
                    if captured is None:
                        if (
                            isinstance(camera_config.get("source"), str)
                            and Path(str(camera_config["source"])).is_file()
                        ):
                            break
                        raise OSError(f"Camera {camera_id} stopped returning frames")
                    frame = captured.image
                    if frame.shape[1] > self.settings.max_frame_width:
                        scale = self.settings.max_frame_width / frame.shape[1]
                        frame = cv2.resize(frame, None, fx=scale, fy=scale)
                    config = self._ota.config
                    inference_started = datetime.now(UTC)
                    detections = await self._infer(camera_id, detector, frame, config)
                    inference_finished = datetime.now(UTC)
                    fps = meter.update()
                    self._camera_fps[camera_id] = fps
                    now = datetime.now(UTC)
                    message = DetectionMessage(
                        site=self.settings.site,
                        device_id=self.settings.device_id,
                        camera_id=camera_id,
                        frame_id=frame_id,
                        capture_timestamp=datetime.fromtimestamp(
                            captured.captured_at_ns / 1_000_000_000, UTC
                        ),
                        timestamp=now,
                        inference_started_at=inference_started,
                        inference_finished_at=inference_finished,
                        model_version=Path(detector.model_path).name,
                        detections=self._serialize_detections(detections, detector.names),
                        frame_width=int(frame.shape[1]),
                        frame_height=int(frame.shape[0]),
                        edge_energy_j=(
                            self._power_mw
                            / 1000
                            * (inference_finished - inference_started).total_seconds()
                            if self._power_mw is not None
                            else None
                        ),
                    )
                    await self._publish_detection(message)
                    rule_events = self.rules.evaluate(
                        camera_id, detections, detector.names, timestamp=now
                    )
                    for rule_event in rule_events:
                        snapshot = self._bounded_snapshot(frame)
                        event_message = rule_event.to_message(
                            self.settings.site,
                            self.settings.device_id,
                            base64.b64encode(snapshot).decode("ascii") if snapshot else None,
                        )
                        await self._publish_event(event_message)
                        await self.notifiers.notify(event_message, snapshot)
                    frame_id += 1
                    if self._model_path != self._ota.detector.model_path:
                        self._model_path = self._ota.detector.model_path
                        self._detectors.clear()
                        detector = self._detector_for(camera_id)
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("Camera {} failed; retrying in {:.1f}s", camera_id, backoff)
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, 60)
            finally:
                if source is not None:
                    await source.close()

    async def _infer(
        self,
        camera_id: str,
        detector: Detector,
        frame: Any,
        config: InferenceConfig,
    ) -> list[Detection]:
        mode = self.settings.mode
        if mode == "cloud-offload":
            return await self._cloud_predict(frame)
        local = (
            await asyncio.to_thread(
                detector.track,
                frame,
                config,
                tracker_config_path(config.tracker) if config.tracking else None,
            )
            if config.tracking
            else await asyncio.to_thread(detector.predict, frame, config)
        )
        if (
            mode == "hybrid"
            and max((item.confidence for item in local), default=0.0)
            < self.settings.hybrid_confidence_threshold
        ):
            return await self._cloud_predict(frame)
        return local

    async def _cloud_predict(self, frame: Any) -> list[Detection]:
        if not self.settings.cloud_api_url or not self.settings.cloud_api_key:
            raise RuntimeError("Cloud inference requires API_URL and API_KEY")
        ok, encoded = cv2.imencode(".jpg", frame)
        if not ok:
            raise RuntimeError("Unable to encode frame for cloud inference")
        headers = {"X-API-Key": self.settings.cloud_api_key}
        async with httpx.AsyncClient(timeout=30) as client:
            response = await client.post(
                f"{self.settings.cloud_api_url.rstrip('/')}/predict",
                headers=headers,
                files={"image": ("frame.jpg", encoded.tobytes(), "image/jpeg")},
            )
            response.raise_for_status()
            payload = response.json()
        return [
            Detection(
                xyxy=tuple(item["bbox_xyxy"]),
                confidence=float(item["confidence"]),
                class_id=int(item["class_id"]),
                track_id=item.get("track_id"),
            )
            for item in payload.get("detections", [])
        ]

    def _detector_for(self, camera_id: str) -> Detector:
        detector = self._detectors.get(camera_id)
        if detector is None or detector.model_path != self._model_path:
            detector = Detector(self._model_path)
            self._detectors[camera_id] = detector
        return detector

    async def _publish_detection(self, message: DetectionMessage) -> None:
        topic = mqtt_topic(message.site, message.device_id, "detections", message.camera_id)
        if self.mqtt.connected:
            try:
                await asyncio.to_thread(self.mqtt.publish, topic, message, 0)
                return
            except (ConnectionError, TimeoutError, OSError):
                logger.warning("Detection publish failed; current QoS 0 frame is not buffered")

    async def _publish_event(self, message: Any) -> None:
        topic = mqtt_topic(message.site, message.device_id, "events", message.camera_id)
        if self.mqtt.connected:
            try:
                await asyncio.to_thread(self.mqtt.publish, topic, message, 1)
                return
            except (ConnectionError, TimeoutError, OSError):
                logger.warning("Event publish failed; queueing for reconnect")
        self.buffer.enqueue(topic, message.model_dump_json(), qos=1)

    async def _heartbeat_loop(self) -> None:
        while not self._stop.is_set():
            await asyncio.to_thread(self._connect_mqtt)
            health = health_snapshot()
            if Path("/proc/device-tree/model").exists():
                power = await asyncio.to_thread(sample_tegrastats, 1)
                self._power_mw = power["power_mw"]
            heartbeat = Heartbeat(
                site=self.settings.site,
                device_id=self.settings.device_id,
                uptime_seconds=time.monotonic() - self._started_at,
                cpu_percent=float(health["cpu_percent"] or 0),
                gpu_percent=health["gpu_percent"],
                ram_used_mb=float(health["ram_used_mb"] or 0),
                ram_percent=float(health["ram_percent"] or 0),
                temperature_c=health["temperature_c"],
                fps=sum(self._camera_fps.values()) / max(len(self._camera_fps), 1),
                model_version=Path(self._model_path).name,
                cameras=[str(camera["id"]) for camera in self.settings.cameras],
            )
            if self.mqtt.connected:
                try:
                    topic = mqtt_topic(self.settings.site, self.settings.device_id, "status")
                    await asyncio.to_thread(self.mqtt.publish, topic, heartbeat, 1, True)
                except (ConnectionError, TimeoutError, OSError):
                    logger.exception("Unable to publish device heartbeat")
            await asyncio.sleep(self.settings.heartbeat_seconds)

    async def _replay_loop(self) -> None:
        while not self._stop.is_set():
            if self.mqtt.connected:
                for message_id, topic, payload, qos, retain in self.buffer.pending():
                    try:
                        await asyncio.to_thread(self.mqtt.publish_raw, topic, payload, qos, retain)
                        self.buffer.acknowledge(message_id)
                    except (ConnectionError, TimeoutError, OSError):
                        logger.warning("Offline queue replay paused at message {}", message_id)
                        break
            await asyncio.sleep(1)

    async def _publish_offline(self) -> None:
        if not self.mqtt.connected:
            return
        payload = OfflineStatus(device_id=self.settings.device_id, reason="graceful_shutdown")
        topic = mqtt_topic(self.settings.site, self.settings.device_id, "status")
        try:
            await asyncio.to_thread(self.mqtt.publish, topic, payload, 1, True)
        except (ConnectionError, TimeoutError, OSError):
            logger.warning("Could not publish graceful offline status")

    def _connect_mqtt(self) -> None:
        if self.mqtt.connected or time.monotonic() < self._mqtt_retry_at:
            return
        try:
            self.mqtt.connect(timeout=3)
            self.mqtt.subscribe(
                mqtt_topic(self.settings.site, self.settings.device_id, "cmd"),
                self._on_command,
            )
        except (OSError, ConnectionError, TimeoutError):
            self._mqtt_retry_at = time.monotonic() + self.settings.reconnect_seconds
            logger.warning(
                "MQTT broker unavailable at {}:{}; retrying",
                self.settings.mqtt_host,
                self.settings.mqtt_port,
            )

    def _on_command(self, _topic: str, payload: bytes) -> None:
        if self._loop is None or not self._loop.is_running():
            logger.warning("Ignoring command received before the edge event loop started")
            return
        self._loop.call_soon_threadsafe(self._schedule_command, payload)

    def _schedule_command(self, payload: bytes) -> None:
        task = asyncio.create_task(self._process_command(payload))
        self._command_tasks.add(task)
        task.add_done_callback(self._command_task_done)

    def _command_task_done(self, task: asyncio.Task[None]) -> None:
        self._command_tasks.discard(task)
        if not task.cancelled() and (error := task.exception()) is not None:
            logger.error("Remote command processing failed: {}", error)

    async def _process_command(self, payload: bytes) -> None:
        """Handle a remote command off the Paho network thread and publish its ack."""
        assert self._command_lock is not None
        async with self._command_lock:
            ack = await asyncio.to_thread(self._handle_command, payload)
            if self._ota.rules_engine is not self.rules:
                self.rules = self._ota.rules_engine
            if self._ota.detector.model_path != self._model_path:
                self._model_path = self._ota.detector.model_path
                self._detectors.clear()
            ack_topic = mqtt_topic(self.settings.site, self.settings.device_id, "cmd/ack")
            try:
                await asyncio.to_thread(self.mqtt.publish, ack_topic, ack, 1)
            except (ConnectionError, TimeoutError, OSError):
                logger.exception("Unable to publish command acknowledgement")

    def _handle_command(self, payload: bytes) -> CommandAck:
        try:
            command = Command.model_validate_json(payload)
        except ValidationError as error:
            ack = CommandAck(
                command_id="invalid",
                device_id=self.settings.device_id,
                status="error",
                message=f"Invalid command payload: {error}"[:500],
            )
        else:
            ack = self._ota.handle(command.model_dump(mode="json"))
        return ack

    def _request_restart(self) -> None:
        if self._loop is not None:
            self._loop.call_soon_threadsafe(self._restart.set)

    async def _restart_camera_tasks(self) -> None:
        for task in self._camera_tasks:
            task.cancel()
        await asyncio.gather(*self._camera_tasks, return_exceptions=True)
        self._camera_tasks = [
            asyncio.create_task(self._camera_worker(camera), name=f"camera-{camera['id']}")
            for camera in self.settings.cameras
        ]

    def _bounded_snapshot(self, frame: Any) -> bytes | None:
        image = frame
        for scale in (1.0, 0.75, 0.5, 0.35):
            resized = cv2.resize(image, None, fx=scale, fy=scale) if scale != 1.0 else image
            for quality in (75, 55, 35):
                ok, encoded = cv2.imencode(".jpg", resized, [cv2.IMWRITE_JPEG_QUALITY, quality])
                if ok and len(encoded) <= self.settings.alert_snapshot_max_bytes:
                    return encoded.tobytes()
        return None

    @staticmethod
    def _serialize_detections(
        detections: list[Detection], names: dict[int, str]
    ) -> list[DetectionItem]:
        return [
            DetectionItem(
                class_id=item.class_id,
                class_name=names.get(item.class_id, str(item.class_id)),
                confidence=item.confidence,
                bbox_xyxy=item.xyxy,
                track_id=item.track_id,
            )
            for item in detections
        ]


async def _main(config_path: str) -> None:
    settings = EdgeSettings.from_yaml(config_path)
    await EdgeAgent(settings).run()


def main() -> None:
    """Load edge configuration and run the edge service."""
    import argparse

    parser = argparse.ArgumentParser(description="Run the YOLO edge agent")
    parser.add_argument("--config", default="configs/edge.yaml")
    args = parser.parse_args()
    asyncio.run(_main(args.config))


if __name__ == "__main__":
    main()
