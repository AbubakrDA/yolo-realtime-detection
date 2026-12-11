"""Local broker integration test; CI supplies Mosquitto, developers may skip."""

import os
import socket
import threading
import uuid

import pytest

from yolo_rt.iot.mqtt_client import MQTTClient


def test_mqtt_publish_subscribe_round_trip() -> None:
    host = os.getenv("MQTT_TEST_HOST")
    if not host:
        pytest.skip("Set MQTT_TEST_HOST to run MQTT integration tests")
    port = int(os.getenv("MQTT_TEST_PORT", "1883"))
    try:
        with socket.create_connection((host, port), timeout=1):
            pass
    except OSError:
        pytest.skip(f"No MQTT broker is listening at {host}:{port}")

    topic = f"vision/integration-{uuid.uuid4().hex}/device/camera/events"
    received = threading.Event()
    payloads: list[bytes] = []
    subscriber = MQTTClient(host, port, client_id=f"sub-{uuid.uuid4().hex}")
    publisher = MQTTClient(host, port, client_id=f"pub-{uuid.uuid4().hex}")
    try:
        subscriber.connect()
        publisher.connect()
        subscriber.subscribe(
            topic, lambda received_topic, payload: payloads.append(payload) or received.set()
        )
        publisher.publish(topic, {"event_type": "integration-test"}, qos=1)
        assert received.wait(5)
        assert payloads == [b'{"event_type":"integration-test"}']
    finally:
        subscriber.disconnect()
        publisher.disconnect()
