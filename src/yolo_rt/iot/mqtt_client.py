"""Paho MQTT v2 client with TLS, topic helpers, and structured payloads."""

import json
import ssl
import threading
from collections.abc import Callable
from typing import Any

import paho.mqtt.client as mqtt
from loguru import logger
from pydantic import BaseModel

from yolo_rt.iot.schemas import mqtt_topic

MessageCallback = Callable[[str, bytes], None]


class MQTTClient:
    """Small synchronous MQTT client suitable for worker threads or async wrappers."""

    def __init__(
        self,
        host: str,
        port: int = 1883,
        client_id: str = "",
        username: str | None = None,
        password: str | None = None,
        tls: bool = False,
        ca_certs: str | None = None,
        lwt_topic: str | None = None,
        lwt_payload: dict[str, Any] | None = None,
        keepalive: int = 60,
    ) -> None:
        self.host = host
        self.port = port
        self._connected = threading.Event()
        self._message_callback: MessageCallback | None = None
        self._client = mqtt.Client(
            callback_api_version=mqtt.CallbackAPIVersion.VERSION2,
            client_id=client_id,
            protocol=mqtt.MQTTv311,
        )
        self._client.on_connect = self._on_connect
        self._client.on_disconnect = self._on_disconnect
        self._client.on_message = self._on_message
        if username:
            self._client.username_pw_set(username, password)
        if tls:
            self._client.tls_set(
                ca_certs=ca_certs,
                cert_reqs=ssl.CERT_REQUIRED,
                tls_version=ssl.PROTOCOL_TLS_CLIENT,
            )
        if lwt_topic:
            self._client.will_set(
                lwt_topic,
                json.dumps(lwt_payload or {"status": "offline"}),
                qos=1,
                retain=True,
            )
        self.keepalive = keepalive

    @property
    def connected(self) -> bool:
        """Whether the broker connection is currently established."""
        return self._connected.is_set()

    def connect(self, timeout: float = 10.0) -> None:
        """Connect to the configured MQTT broker and start its network thread."""
        result = self._client.connect(self.host, self.port, self.keepalive)
        if result != mqtt.MQTT_ERR_SUCCESS:
            raise ConnectionError(f"MQTT connect failed with code {result}")
        self._client.loop_start()
        if not self._connected.wait(timeout):
            self._client.loop_stop()
            raise TimeoutError(f"Timed out connecting to MQTT broker {self.host}:{self.port}")

    def publish(
        self,
        topic: str,
        payload: BaseModel | dict[str, Any],
        qos: int = 1,
        retain: bool = False,
        timeout: float = 5.0,
    ) -> int:
        """Publish a validated model or dictionary as compact UTF-8 JSON."""
        if isinstance(payload, BaseModel):
            data = payload.model_dump(mode="json")
        else:
            data = payload
        info = self._client.publish(
            topic,
            json.dumps(data, separators=(",", ":"), ensure_ascii=False),
            qos=qos,
            retain=retain,
        )
        if info.rc != mqtt.MQTT_ERR_SUCCESS:
            raise ConnectionError(f"MQTT publish to {topic} failed with code {info.rc}")
        info.wait_for_publish(timeout=timeout)
        if not info.is_published():
            raise TimeoutError(f"MQTT publish to {topic} did not complete")
        return int(info.mid)

    def publish_raw(
        self,
        topic: str,
        payload: bytes,
        qos: int = 1,
        retain: bool = False,
        timeout: float = 5.0,
    ) -> int:
        """Publish already-serialized bytes without wrapping or re-encoding them."""
        info = self._client.publish(topic, payload, qos=qos, retain=retain)
        if info.rc != mqtt.MQTT_ERR_SUCCESS:
            raise ConnectionError(f"MQTT publish to {topic} failed with code {info.rc}")
        info.wait_for_publish(timeout=timeout)
        if not info.is_published():
            raise TimeoutError(f"MQTT publish to {topic} did not complete")
        return int(info.mid)

    def subscribe(self, topic: str, callback: MessageCallback, qos: int = 1) -> None:
        """Subscribe to a topic and register its payload callback."""
        self._message_callback = callback
        result, _ = self._client.subscribe(topic, qos=qos)
        if result != mqtt.MQTT_ERR_SUCCESS:
            raise ConnectionError(f"MQTT subscribe to {topic} failed with code {result}")

    def publish_device_message(
        self,
        site: str,
        device_id: str,
        camera_id: str,
        channel: str,
        payload: BaseModel,
        qos: int | None = None,
        retain: bool = False,
    ) -> int:
        """Publish a camera-scoped IoT message using standard topic/QoS defaults."""
        topic = mqtt_topic(site, device_id, channel, camera_id)
        selected_qos = qos if qos is not None else (0 if channel == "detections" else 1)
        return self.publish(topic, payload, qos=selected_qos, retain=retain)

    def disconnect(self) -> None:
        """Stop the MQTT network thread and disconnect cleanly."""
        self._connected.clear()
        self._client.disconnect()
        self._client.loop_stop()

    def _on_connect(
        self,
        client: mqtt.Client,
        userdata: Any,
        connect_flags: mqtt.ConnectFlags,
        reason_code: mqtt.ReasonCode,
        properties: mqtt.Properties | None,
    ) -> None:
        if reason_code.is_failure:
            logger.error("MQTT connection rejected: {}", reason_code)
            return
        self._connected.set()
        logger.info("Connected to MQTT broker {}:{}", self.host, self.port)

    def _on_disconnect(
        self,
        client: mqtt.Client,
        userdata: Any,
        disconnect_flags: mqtt.DisconnectFlags,
        reason_code: mqtt.ReasonCode,
        properties: mqtt.Properties | None,
    ) -> None:
        self._connected.clear()
        logger.warning("Disconnected from MQTT broker: {}", reason_code)

    def _on_message(
        self,
        client: mqtt.Client,
        userdata: Any,
        message: mqtt.MQTTMessage,
    ) -> None:
        if self._message_callback is not None:
            try:
                self._message_callback(message.topic, bytes(message.payload))
            except Exception:
                logger.exception("MQTT message callback failed for {}", message.topic)
