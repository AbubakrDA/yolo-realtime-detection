"""Research bandwidth and edge-energy calculation contracts."""

from datetime import UTC, datetime, timedelta

import pytest

from yolo_rt.iot.research import capture_latency_ms


def test_capture_latency_clamps_clock_skew_to_zero() -> None:
    now = datetime.now(UTC)
    assert capture_latency_ms(now, now + timedelta(milliseconds=12)) == pytest.approx(12)
    assert capture_latency_ms(now, now - timedelta(seconds=1)) == 0
