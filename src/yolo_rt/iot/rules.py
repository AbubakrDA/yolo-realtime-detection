"""YAML-configurable spatial, count, dwell, and loitering rules."""

from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml
from shapely.geometry import LineString, Point, Polygon

from yolo_rt.detector import Detection
from yolo_rt.iot.schemas import EdgeEvent, RuleDefinition


@dataclass(frozen=True)
class RuleEvent:
    """A rule match with its stable rule and track identifiers."""

    rule_id: str
    event_type: str
    camera_id: str
    timestamp: datetime
    severity: str
    track_id: int | None
    class_name: str | None
    details: dict[str, Any]

    def to_message(self, site: str, device_id: str, snapshot_jpeg_base64: str | None = None) -> EdgeEvent:
        """Convert to the MQTT event schema."""
        return EdgeEvent(
            site=site,
            device_id=device_id,
            camera_id=self.camera_id,
            event_type=self.event_type,
            rule_id=self.rule_id,
            timestamp=self.timestamp,
            capture_timestamp=self.timestamp,
            severity=self.severity,  # type: ignore[arg-type]
            track_id=self.track_id,
            class_name=self.class_name,
            details=self.details,
            snapshot_jpeg_base64=snapshot_jpeg_base64,
        )


class RulesEngine:
    """Evaluate validated per-camera rules with debounce and cooldown state."""

    def __init__(self, rules: list[RuleDefinition] | None = None) -> None:
        self.rules = {rule.id: rule for rule in (rules or [])}
        self._last_fired: dict[str, datetime] = {}
        self._debounce_counts: dict[tuple[str, int | None], int] = defaultdict(int)
        self._entered_at: dict[tuple[str, int], datetime] = {}
        self._previous_points: dict[tuple[str, int], Point] = {}

    @classmethod
    def from_yaml(cls, path: str | Path) -> "RulesEngine":
        """Load a YAML file containing a ``rules`` list."""
        with Path(path).open("r", encoding="utf-8") as file:
            document = yaml.safe_load(file) or {}
        rules = document.get("rules", []) if isinstance(document, dict) else None
        if not isinstance(rules, list):
            raise ValueError("Rules YAML must contain a list under 'rules'.")
        return cls([RuleDefinition.model_validate(item) for item in rules])

    def replace_rules(self, rules: list[RuleDefinition]) -> None:
        """Replace the active rules and clear associated geometry state."""
        self.rules = {rule.id: rule for rule in rules}
        self._last_fired.clear()
        self._debounce_counts.clear()
        self._entered_at.clear()
        self._previous_points.clear()

    def evaluate(
        self,
        camera_id: str,
        detections: list[Detection],
        names: dict[int, str],
        timestamp: datetime | None = None,
    ) -> list[RuleEvent]:
        """Evaluate every enabled rule for a single camera frame."""
        now = timestamp or datetime.now(timezone.utc)
        events: list[RuleEvent] = []
        for rule in self.rules.values():
            if not rule.enabled or (rule.camera_ids and camera_id not in rule.camera_ids):
                continue
            selected = [
                item
                for item in detections
                if not rule.classes or names.get(item.class_id, str(item.class_id)) in rule.classes
            ]
            matches = self._matches(rule, camera_id, selected, names, now)
            for detection, details in matches:
                key = (rule.id, detection.track_id if detection else None)
                self._debounce_counts[key] += 1
                if self._debounce_counts[key] < rule.debounce_frames:
                    continue
                last_fired = self._last_fired.get(rule.id)
                if last_fired and (now - last_fired).total_seconds() < rule.cooldown_seconds:
                    continue
                self._last_fired[rule.id] = now
                events.append(
                    RuleEvent(
                        rule_id=rule.id,
                        event_type=rule.type,
                        camera_id=camera_id,
                        timestamp=now,
                        severity=rule.severity,
                        track_id=detection.track_id if detection else None,
                        class_name=(
                            names.get(detection.class_id, str(detection.class_id))
                            if detection
                            else None
                        ),
                        details=details,
                    )
                )
        return events

    def _matches(
        self,
        rule: RuleDefinition,
        camera_id: str,
        detections: list[Detection],
        names: dict[int, str],
        now: datetime,
    ) -> list[tuple[Detection | None, dict[str, Any]]]:
        if rule.type == "class_count":
            if len(detections) >= rule.threshold:
                return [(None, {"count": len(detections), "threshold": rule.threshold})]
            self._debounce_counts.pop((rule.id, None), None)
            return []
        matches: list[tuple[Detection | None, dict[str, Any]]] = []
        polygon = Polygon(rule.polygon) if rule.polygon else None
        line = LineString(rule.line) if rule.line else None
        for detection in detections:
            track_id = detection.track_id
            identity = track_id if track_id is not None else id(detection)
            point = Point(
                (detection.xyxy[0] + detection.xyxy[2]) / 2,
                (detection.xyxy[1] + detection.xyxy[3]) / 2,
            )
            key = (rule.id, identity)
            if rule.type == "zone_intrusion" and polygon and polygon.covers(point):
                matches.append((detection, {"x": point.x, "y": point.y}))
            elif rule.type in {"dwell_time", "loitering"} and polygon:
                if polygon.covers(point):
                    entered_at = self._entered_at.setdefault(key, now)
                    dwell = (now - entered_at).total_seconds()
                    if dwell >= rule.duration_seconds:
                        matches.append((detection, {"dwell_seconds": dwell}))
                else:
                    self._entered_at.pop(key, None)
            elif rule.type == "line_crossing" and line and track_id is not None:
                previous = self._previous_points.get(key)
                if previous is not None and _segments_intersect(
                    (previous.x, previous.y),
                    (point.x, point.y),
                    rule.line[0],
                    rule.line[1],
                ):
                    direction = _crossing_direction(previous, point, line)
                    matches.append(
                        (detection, {"direction": direction, "x": point.x, "y": point.y})
                    )
                self._previous_points[key] = point
        return matches


def _segments_intersect(
    movement_start: tuple[float, float],
    movement_end: tuple[float, float],
    line_start: tuple[float, float],
    line_end: tuple[float, float],
) -> bool:
    """Return whether two closed line segments intersect."""
    return LineString([movement_start, movement_end]).intersects(
        LineString([line_start, line_end])
    )


def _crossing_direction(previous: Point, current: Point, line: LineString) -> str:
    """Classify a track's signed movement across the directed rule line."""
    start = line.coords[0]
    end = line.coords[-1]
    before = (end[0] - start[0]) * (previous.y - start[1]) - (
        end[1] - start[1]
    ) * (previous.x - start[0])
    after = (end[0] - start[0]) * (current.y - start[1]) - (
        end[1] - start[1]
    ) * (current.x - start[0])
    return "in" if before <= 0 < after else "out"
