"""Geometry, cooldown, dwell, and count rule tests."""

from datetime import UTC, datetime, timedelta

import pytest

from yolo_rt.detector import Detection
from yolo_rt.iot.rules import RulesEngine
from yolo_rt.iot.schemas import RuleDefinition


def _detection(x: float, y: float, track_id: int = 1) -> Detection:
    return Detection((x - 1, y - 1, x + 1, y + 1), 0.9, 0, track_id)


def test_polygon_intrusion_obeys_camera_and_class() -> None:
    rule = RuleDefinition(
        id="zone",
        name="Zone",
        type="zone_intrusion",
        camera_ids=["cam-1"],
        classes=["person"],
        polygon=[(0, 0), (10, 0), (10, 10), (0, 10)],
    )
    engine = RulesEngine([rule])

    assert len(engine.evaluate("cam-1", [_detection(5, 5)], {0: "person"})) == 1
    assert engine.evaluate("cam-2", [_detection(5, 5)], {0: "person"}) == []
    assert engine.evaluate("cam-1", [_detection(50, 50)], {0: "person"}) == []


def test_line_crossing_counts_direction_per_track_and_camera() -> None:
    rule = RuleDefinition(
        id="line",
        name="Gate",
        type="line_crossing",
        line=((5, 0), (5, 10)),
        cooldown_seconds=0,
    )
    engine = RulesEngine([rule])
    now = datetime.now(UTC)

    assert engine.evaluate("cam-1", [_detection(3, 5)], {0: "person"}, now) == []
    entering = engine.evaluate(
        "cam-1", [_detection(7, 5)], {0: "person"}, now + timedelta(seconds=1)
    )
    assert entering[0].details["direction"] == "in"
    assert (
        engine.evaluate("cam-2", [_detection(7, 5)], {0: "person"}, now + timedelta(seconds=2))
        == []
    )


def test_dwell_resets_after_track_leaves_or_disappears() -> None:
    rule = RuleDefinition(
        id="dwell",
        name="Wait",
        type="dwell_time",
        polygon=[(0, 0), (10, 0), (10, 10), (0, 10)],
        duration_seconds=2,
    )
    engine = RulesEngine([rule])
    now = datetime.now(UTC)

    assert engine.evaluate("cam-1", [_detection(5, 5)], {0: "person"}, now) == []
    assert engine.evaluate("cam-1", [], {0: "person"}, now + timedelta(seconds=5)) == []
    assert (
        engine.evaluate("cam-1", [_detection(5, 5)], {0: "person"}, now + timedelta(seconds=6))
        == []
    )
    events = engine.evaluate("cam-1", [_detection(5, 5)], {0: "person"}, now + timedelta(seconds=9))
    assert events[0].details["dwell_seconds"] == 3


def test_class_count_debounce_and_cooldown() -> None:
    rule = RuleDefinition(
        id="crowd",
        name="Crowd",
        type="class_count",
        threshold=2,
        cooldown_seconds=5,
        debounce_frames=2,
    )
    engine = RulesEngine([rule])
    two = [_detection(1, 1, 1), _detection(2, 2, 2)]
    now = datetime.now(UTC)

    assert engine.evaluate("cam-1", two, {0: "person"}, now) == []
    assert len(engine.evaluate("cam-1", two, {0: "person"}, now + timedelta(seconds=1))) == 1
    assert engine.evaluate("cam-1", [], {0: "person"}, now + timedelta(seconds=2)) == []
    assert engine.evaluate("cam-1", two, {0: "person"}, now + timedelta(seconds=3)) == []


def test_invalid_geometry_is_rejected_before_frame_processing() -> None:
    invalid_polygon = RuleDefinition(
        id="bow-tie",
        name="Invalid",
        type="zone_intrusion",
        polygon=[(0, 0), (10, 10), (0, 10), (10, 0)],
    )
    invalid_line = RuleDefinition(
        id="zero-line",
        name="Invalid",
        type="line_crossing",
        line=((3, 3), (3, 3)),
    )

    with pytest.raises(ValueError, match="polygon must be valid"):
        RulesEngine([invalid_polygon])
    with pytest.raises(ValueError, match="endpoints must be distinct"):
        RulesEngine([invalid_line])
