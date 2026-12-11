"""Download official Ultralytics YOLO weights into the project weights folder."""

import argparse
import shutil
from pathlib import Path

from loguru import logger


def main() -> None:
    """Download model assets selected from the supported family list."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--models",
        nargs="+",
        default=["yolo26n.pt"],
        help="Ultralytics model names (for example yolo26n.pt yolo11s.pt)",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("weights"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    try:
        from ultralytics import YOLO
    except ImportError as error:
        raise SystemExit("Install project requirements before downloading weights.") from error
    for model_name in args.models:
        if not model_name.endswith(".pt"):
            parser.error(f"Expected a .pt model name, got: {model_name}")
        model = YOLO(model_name)
        source = Path(model.ckpt_path)
        destination = args.output_dir / Path(model_name).name
        if source.resolve() != destination.resolve():
            shutil.copy2(source, destination)
        logger.info("Available weights: {}", destination)


if __name__ == "__main__":
    main()
