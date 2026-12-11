"""Shared API authentication, rate limiting, storage, and MQTT dependencies."""

import hmac
import os
import threading
import time
from collections import defaultdict, deque
from typing import Annotated

from fastapi import Header, HTTPException, Request, status

from yolo_rt.iot.mqtt_client import MQTTClient
from yolo_rt.iot.schemas import mqtt_topic
from yolo_rt.iot.storage import SQLiteStore

_store: SQLiteStore | None = None
_mqtt: MQTTClient | None = None


def get_store() -> SQLiteStore:
    """Return one process-wide SQLite query index."""
    global _store
    if _store is None:
        _store = SQLiteStore(os.getenv("IOT_SQLITE_PATH", "results/iot/events.sqlite"))
    return _store


def get_mqtt() -> MQTTClient:
    """Return one process-wide MQTT publisher."""
    global _mqtt
    if _mqtt is None:
        _mqtt = MQTTClient(
            os.getenv("MQTT_HOST", "mosquitto"),
            int(os.getenv("MQTT_PORT", "1883")),
            client_id="vision-api",
            username=os.getenv("MQTT_USERNAME"),
            password=os.getenv("MQTT_PASSWORD"),
            tls=os.getenv("MQTT_TLS", "false").lower() == "true",
            ca_certs=os.getenv("MQTT_CA_CERTS"),
        )
    return _mqtt


async def require_api_key(
    x_api_key: Annotated[str | None, Header(alias="X-API-Key")] = None,
) -> None:
    """Require a configured API key and compare it in constant time."""
    configured = os.getenv("API_KEY")
    if not configured:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="API_KEY is not configured",
        )
    if x_api_key is None or not hmac.compare_digest(x_api_key, configured):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API key",
        )


class SlidingWindowLimiter:
    """Simple per-client in-memory request limiter for a single API worker."""

    def __init__(self, requests: int = 120, window_seconds: int = 60) -> None:
        self.requests = requests
        self.window_seconds = window_seconds
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def check(self, client: str) -> bool:
        """Return false after the configured request budget is exhausted."""
        now = time.monotonic()
        with self._lock:
            hits = self._hits[client]
            while hits and now - hits[0] >= self.window_seconds:
                hits.popleft()
            if len(hits) >= self.requests:
                return False
            hits.append(now)
        return True


limiter = SlidingWindowLimiter(
    requests=int(os.getenv("API_RATE_LIMIT", "120")),
    window_seconds=int(os.getenv("API_RATE_WINDOW_SECONDS", "60")),
)


def publish_command(site: str, device_id: str, command: dict) -> int:
    """Publish a validated command to a device's command topic."""
    client = get_mqtt()
    if not client.connected:
        client.connect(timeout=3)
    topic = mqtt_topic(site, device_id, "cmd")
    return client.publish(topic, command, qos=1)


def device_site(device_id: str) -> str:
    """Resolve the current site for a device, defaulting to the local site."""
    device = get_store().get_device(device_id)
    return str(device["site"]) if device else "local"


def rate_limit(request: Request) -> None:
    """Raise HTTP 429 if the client address exceeded the configured window."""
    client = request.client.host if request.client else "unknown"
    if not limiter.check(client):
        raise HTTPException(status_code=429, detail="Rate limit exceeded")
