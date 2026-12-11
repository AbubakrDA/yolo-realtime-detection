"""FPS and latency summary tests."""

import pytest

from yolo_rt.metrics import FPSMeter, summarize_latencies


def test_fps_meter_uses_rolling_window() -> None:
    meter = FPSMeter(window_size=2)
    assert meter.update(1.0) == 0.0
    assert meter.update(2.0) == 1.0
    assert meter.update(2.5) == pytest.approx(4 / 3)
    assert meter.update(3.0) == 2.0
    meter.reset()
    assert meter.fps == 0.0


def test_latency_summary_percentiles() -> None:
    summary = summarize_latencies([1.0, 2.0, 3.0, 4.0, 100.0])
    assert summary.mean_ms == pytest.approx(22.0)
    assert summary.p50_ms == 3.0
    assert summary.p95_ms == pytest.approx(80.8)


@pytest.mark.parametrize("values", [[], [-1.0], [float("nan")]])
def test_latency_summary_rejects_invalid_samples(values: list[float]) -> None:
    with pytest.raises(ValueError):
        summarize_latencies(values)
