"""Import a timestamped external power-meter CSV into IoT research results."""

import argparse
from pathlib import Path

from yolo_rt.iot.research import ResearchRecorder


def main() -> None:
    """Validate power-meter rows and write a separate normalized result CSV."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="CSV with a timestamp column")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/iot/research.csv"),
        help="Research CSV path; imported power data is written beside it",
    )
    arguments = parser.parse_args()
    recorder = ResearchRecorder(arguments.output)
    count = recorder.import_power_csv(arguments.source)
    print(f"Imported {count} power-meter samples to {recorder.output_path.parent}")


if __name__ == "__main__":
    main()
