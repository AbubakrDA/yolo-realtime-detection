"""Helpers for tracker selection and unique object accounting."""

from collections import defaultdict
from pathlib import Path

from yolo_rt.detector import Detection

TRACKER_CONFIGS = {
    "bytetrack": Path("configs/trackers/bytetrack.yaml"),
    "botsort": Path("configs/trackers/botsort.yaml"),
}


def tracker_config_path(tracker: str) -> Path:
    """Return a known tracker YAML path or raise a clear validation error."""
    try:
        return TRACKER_CONFIGS[tracker.lower()]
    except KeyError as error:
        raise ValueError(f"Unsupported tracker '{tracker}'") from error


def unique_track_counts(detections: list[Detection], names: dict[int, str]) -> dict[str, int]:
    """Count unique tracked IDs per class in the supplied frame or sequence."""
    ids_by_class: dict[str, set[int]] = defaultdict(set)
    for detection in detections:
        if detection.track_id is not None:
            label = names.get(detection.class_id, str(detection.class_id))
            ids_by_class[label].add(detection.track_id)
    return {label: len(ids) for label, ids in sorted(ids_by_class.items())}
