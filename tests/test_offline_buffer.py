"""Durable FIFO semantics for the edge MQTT offline queue."""

from pathlib import Path

import pytest

from yolo_rt.edge.offline_buffer import OfflineBuffer


def test_queue_persists_until_acknowledged(tmp_path: Path) -> None:
    database = tmp_path / "offline.sqlite"
    queue = OfflineBuffer(database)
    first = queue.enqueue("vision/lab/device/camera/events", '{"ok":1}', qos=1)
    second = queue.enqueue("vision/lab/device/camera/events", b'{"ok":2}', qos=2, retain=True)

    assert queue.size() == 2
    assert queue.pending() == [
        (first, "vision/lab/device/camera/events", b'{"ok":1}', 1, False),
        (second, "vision/lab/device/camera/events", b'{"ok":2}', 2, True),
    ]
    assert queue.acknowledge(first) is True
    assert queue.acknowledge(first) is False
    assert OfflineBuffer(database).size() == 1


@pytest.mark.parametrize("topic,qos", [("", 1), ("vision/test", 3)])
def test_queue_rejects_bad_message_parameters(tmp_path: Path, topic: str, qos: int) -> None:
    with pytest.raises(ValueError):
        OfflineBuffer(tmp_path / "buffer.sqlite").enqueue(topic, "payload", qos)
