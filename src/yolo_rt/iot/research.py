"""Capture end-to-end latency, metadata bandwidth, and edge-energy estimates."""

import csv
import threading
from datetime import UTC, datetime
from pathlib import Path


class ResearchRecorder:
    """Append reproducibility measurements to a long-form CSV file."""

    FIELDS = (
        "timestamp_utc",
        "site",
        "device_id",
        "camera_id",
        "capture_to_ingest_ms",
        "metadata_bytes",
        "metadata_bytes_per_second",
        "raw_frame_baseline_bytes",
        "raw_frame_bytes_per_second",
        "energy_j_per_inference",
    )

    def __init__(self, output_path: str | Path = "results/iot/research.csv") -> None:
        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def record(
        self,
        site: str,
        device_id: str,
        camera_id: str,
        capture_to_ingest_ms: float | None,
        metadata_bytes: int,
        raw_frame_baseline_bytes: int,
        energy_j_per_inference: float | None = None,
        frame_interval_seconds: float | None = None,
    ) -> None:
        """Append one message-level measurement with normalized metadata."""
        row = {
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "site": site,
            "device_id": device_id,
            "camera_id": camera_id,
            "capture_to_ingest_ms": capture_to_ingest_ms,
            "metadata_bytes": metadata_bytes,
            "metadata_bytes_per_second": (
                metadata_bytes / frame_interval_seconds
                if frame_interval_seconds and frame_interval_seconds > 0
                else None
            ),
            "raw_frame_baseline_bytes": raw_frame_baseline_bytes,
            "raw_frame_bytes_per_second": (
                raw_frame_baseline_bytes / frame_interval_seconds
                if frame_interval_seconds and frame_interval_seconds > 0
                else None
            ),
            "energy_j_per_inference": energy_j_per_inference,
        }
        with self._lock:
            new_file = not self.output_path.exists()
            with self.output_path.open("a", encoding="utf-8", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=self.FIELDS)
                if new_file:
                    writer.writeheader()
                writer.writerow(row)

    def import_power_csv(self, source: str | Path) -> int:
        """Validate and append external power-meter data as a separate CSV."""
        from yolo_rt.edge.health import import_power_csv

        rows = import_power_csv(source)
        output = self.output_path.with_name(f"{self.output_path.stem}_power_import.csv")
        with output.open("w", encoding="utf-8", newline="") as file:
            fields = sorted({key for row in rows for key in row})
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        return len(rows)


def capture_latency_ms(capture_timestamp: datetime, received_at: datetime) -> float:
    """Calculate capture-to-ingest latency, preserving source timezone semantics."""
    if capture_timestamp.tzinfo is None or received_at.tzinfo is None:
        raise ValueError("Capture and receive timestamps must include timezone information")
    return max(0.0, (received_at - capture_timestamp).total_seconds() * 1000)
