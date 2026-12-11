"""YAML-configurable spatial, count, dwell, and loitering rules."""

from collections import defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime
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

    def to_message(
        self, site: str, device_id: str, snapshot_jpeg_base64: str | None = None
    ) -> EdgeEvent:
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
        selected_rules = rules or []
        _validate_rule_shapes(selected_rules)
        self.rules = {rule.id: rule for rule in selected_rules}
        self._last_fired: dict[tuple[str, str], datetime] = {}
        self._debounce_counts: dict[tuple[str, str, int | None], int] = defaultdict(int)
        self._entered_at: dict[tuple[str, str, int], datetime] = {}
        self._previous_points: dict[tuple[str, str, int], Point] = {}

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
        _validate_rule_shapes(rules)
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
        now = timestamp or datetime.now(UTC)
        events: list[RuleEvent] = []
        for rule in self.rules.values():
            if not rule.enabled or (rule.camera_ids and camera_id not in rule.camera_ids):
                continue
            selected = [
                item
                for item in detections
                if not rule.classes or names.get(item.class_id, str(item.class_id)) in rule.classes
            ]
            observed_tracks = {item.track_id for item in selected if item.track_id is not None}
            for state in (self._entered_at, self._previous_points):
                for key in list(state):
                    if key[0] == rule.id and key[1] == camera_id and key[2] not in observed_tracks:
                        state.pop(key, None)
            if rule.type in {"dwell_time", "loitering", "line_crossing"}:
                selected = [item for item in selected if item.track_id is not None]
            matches = self._matches(rule, camera_id, selected, names, now)
            active_keys: set[tuple[str, str, int | None]] = set()
            for detection, details in matches:
                key = (rule.id, camera_id, detection.track_id if detection else None)
                active_keys.add(key)
                self._debounce_counts[key] += 1
                if self._debounce_counts[key] < rule.debounce_frames:
                    continue
                cooldown_key = (rule.id, camera_id)
                last_fired = self._last_fired.get(cooldown_key)
                if last_fired and (now - last_fired).total_seconds() < rule.cooldown_seconds:
                    continue
                self._last_fired[cooldown_key] = now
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
            for key in list(self._debounce_counts):
                if key[0] == rule.id and key not in active_keys:
                    self._debounce_counts.pop(key, None)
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
            point = Point(
                (detection.xyxy[0] + detection.xyxy[2]) / 2,
                (detection.xyxy[1] + detection.xyxy[3]) / 2,
            )
            key = (rule.id, camera_id, track_id) if track_id is not None else None
            if rule.type == "zone_intrusion" and polygon and polygon.covers(point):
                matches.append((detection, {"x": point.x, "y": point.y}))
            elif rule.type in {"dwell_time", "loitering"} and polygon:
                if key is None:
                    continue
                if polygon.covers(point):
                    entered_at = self._entered_at.setdefault(key, now)
                    dwell = (now - entered_at).total_seconds()
                    if dwell >= rule.duration_seconds:
                        matches.append((detection, {"dwell_seconds": dwell}))
                else:
                    self._entered_at.pop(key, None)
            elif rule.type == "line_crossing" and line and track_id is not None:
                assert key is not None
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
    return LineString([movement_start, movement_end]).intersects(LineString([line_start, line_end]))


def _validate_rule_shapes(rules: list[RuleDefinition]) -> None:
    """Reject invalid configured polygons and lines before frame processing."""
    for rule in rules:
        if rule.polygon:
            polygon = Polygon(rule.polygon)
            if not polygon.is_valid or polygon.area == 0:
                raise ValueError(f"Rule '{rule.id}' polygon must be valid and have non-zero area")
        if rule.line and LineString(rule.line).length == 0:
            raise ValueError(f"Rule '{rule.id}' line endpoints must be distinct")


def _crossing_direction(previous: Point, current: Point, line: LineString) -> str:
    """Classify a track's signed movement across the directed rule line."""
    start = line.coords[0]
    end = line.coords[-1]
    before = (end[0] - start[0]) * (previous.y - start[1]) - (end[1] - start[1]) * (
        previous.x - start[0]
    )
    after = (end[0] - start[0]) * (current.y - start[1]) - (end[1] - start[1]) * (
        current.x - start[0]
    )
    return "in" if before >= 0 > after else "out"
