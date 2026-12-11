"""Publish realistic synthetic edge traffic for a local IoT demonstration."""

import argparse
import asyncio
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from threading import Lock

import cv2
import numpy as np
from loguru import logger

from yolo_rt.iot.mqtt_client import MQTTClient
from yolo_rt.iot.schemas import (
    DetectionItem,
    DetectionMessage,
    EdgeEvent,
    Heartbeat,
    OfflineStatus,
    mqtt_topic,
)


class FrameFeeder:
    """Cycle a local sample video or generate frames when no sample is supplied."""

    def __init__(self, path: Path | None) -> None:
        self.capture = cv2.VideoCapture(str(path)) if path and path.is_file() else None
        if self.capture is not None and not self.capture.isOpened():
            logger.warning("Sample video {} could not be opened; using generated frames", path)
            self.capture.release()
            self.capture = None
        self.index = 0
        self._lock = Lock()

    def next(self) -> tuple[np.ndarray, int]:
        """Return the next BGR frame and source capture timestamp."""
        with self._lock:
            if self.capture is not None:
                ok, frame = self.capture.read()
                if not ok:
                    self.capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ok, frame = self.capture.read()
                if ok:
                    self.index += 1
                    return frame, time.time_ns()
            frame = np.zeros((480, 640, 3), dtype=np.uint8)
            x = (self.index * 13) % 500
            cv2.rectangle(frame, (x, 150), (x + 80, 310), (60, 180, 90), -1)
            cv2.putText(
                frame,
                "SIMULATED EDGE CAMERA",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2,
            )
            self.index += 1
            return frame, time.time_ns()

    def close(self) -> None:
        """Release the source video handle."""
        if self.capture is not None:
            self.capture.release()


class SimulatedDevice:
    """One fake edge node emitting detections, alerts, and health telemetry."""

    def __init__(
        self,
        site: str,
        device_id: str,
        host: str,
        port: int,
        feeder: FrameFeeder,
        interval: float,
    ) -> None:
        self.site = site
        self.device_id = device_id
        self.camera_id = "camera-1"
        self.feeder = feeder
        self.interval = interval
        self.client = MQTTClient(
            host,
            port,
            client_id=f"sim-{device_id}",
            lwt_topic=mqtt_topic(site, device_id, "status"),
            lwt_payload=OfflineStatus(device_id=device_id).model_dump(mode="json"),
        )
        self.started_at = time.monotonic()
        self._stop = asyncio.Event()

    async def run(self) -> None:
        """Connect and publish until cancelled."""
        await asyncio.to_thread(self.client.connect, 10)
        frame_id = 0
        try:
            while not self._stop.is_set():
                frame, capture_ns = await asyncio.to_thread(self.feeder.next)
                now = datetime.now(UTC)
                inference_start = now - timedelta(milliseconds=18 + frame_id % 7)
                inference_end = now - timedelta(milliseconds=3)
                width, height = frame.shape[1], frame.shape[0]
                x1 = float((frame_id * 13) % max(width - 100, 1))
                detections = [
                    DetectionItem(
                        class_id=0,
                        class_name="person",
                        confidence=round(0.7 + (frame_id % 20) / 100, 3),
                        bbox_xyxy=(x1, 120.0, min(x1 + 80, width - 1), 300.0),
                        track_id=frame_id % 5 + 1,
                    )
                ]
                message = DetectionMessage(
                    site=self.site,
                    device_id=self.device_id,
                    camera_id=self.camera_id,
                    frame_id=frame_id,
                    capture_timestamp=datetime.fromtimestamp(capture_ns / 1e9, UTC),
                    timestamp=now,
                    inference_started_at=inference_start,
                    inference_finished_at=inference_end,
                    model_version="yolo26n.pt (simulated)",
                    frame_width=width,
                    frame_height=height,
                    detections=detections,
                )
                await asyncio.to_thread(
                    self.client.publish_device_message,
                    self.site,
                    self.device_id,
                    self.camera_id,
                    "detections",
                    message,
                )
                if frame_id % 25 == 0:
                    event = EdgeEvent(
                        site=self.site,
                        device_id=self.device_id,
                        camera_id=self.camera_id,
                        event_type="zone_intrusion",
                        rule_id="demo-zone",
                        severity="warning",
                        track_id=detections[0].track_id,
                        class_name="person",
                        capture_timestamp=message.capture_timestamp,
                        details={"zone": "demo-loading-zone", "simulated": True},
                    )
                    await asyncio.to_thread(
                        self.client.publish_device_message,
                        self.site,
                        self.device_id,
                        self.camera_id,
                        "events",
                        event,
                    )
                if frame_id % 10 == 0:
                    heartbeat = Heartbeat(
                        site=self.site,
                        device_id=self.device_id,
                        uptime_seconds=time.monotonic() - self.started_at,
                        cpu_percent=float(20 + frame_id % 50),
                        gpu_percent=None,
                        ram_used_mb=320 + frame_id % 30,
                        ram_percent=32,
                        temperature_c=48 + frame_id % 10,
                        fps=1 / self.interval,
                        model_version="yolo26n.pt (simulated)",
                        cameras=[self.camera_id],
                    )
                    topic = mqtt_topic(self.site, self.device_id, "status")
                    await asyncio.to_thread(self.client.publish, topic, heartbeat, 1, True)
                frame_id += 1
                await asyncio.sleep(self.interval)
        finally:
            offline = OfflineStatus(device_id=self.device_id, reason="simulator_stopped")
            try:
                await asyncio.to_thread(
                    self.client.publish,
                    mqtt_topic(self.site, self.device_id, "status"),
                    offline,
                    1,
                    True,
                )
            finally:
                self.client.disconnect()


async def _run(args: argparse.Namespace) -> None:
    feeder = FrameFeeder(args.video)
    devices = [
        SimulatedDevice(
            args.site,
            f"{args.device_prefix}-{index + 1:02d}",
            args.mqtt_host,
            args.mqtt_port,
            feeder,
            args.interval,
        )
        for index in range(args.devices)
    ]
    tasks = [asyncio.create_task(device.run()) for device in devices]
    try:
        await asyncio.gather(*tasks)
    finally:
        feeder.close()


def main() -> None:
    """Parse simulator options and run fake camera devices."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", type=int, default=2)
    parser.add_argument("--device-prefix", default="sim-edge")
    parser.add_argument("--site", default="demo-site")
    parser.add_argument("--mqtt-host", default="localhost")
    parser.add_argument("--mqtt-port", type=int, default=1883)
    parser.add_argument("--interval", type=float, default=0.5)
    parser.add_argument("--video", type=Path, default=Path("data/samples/demo.mp4"))
    args = parser.parse_args()
    if args.devices < 1 or args.interval <= 0:
        parser.error("--devices and --interval must be positive")
    try:
        asyncio.run(_run(args))
    except KeyboardInterrupt:
        logger.info("Simulator stopped")


if __name__ == "__main__":
    main()
