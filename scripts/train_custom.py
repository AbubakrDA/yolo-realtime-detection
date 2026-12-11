"""Fine-tune a YOLO detector from a user-provided dataset YAML."""

import argparse
from pathlib import Path

from loguru import logger

from yolo_rt.utils import set_seed


def main() -> None:
    """Launch an Ultralytics training run with explicit reproducibility settings."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Dataset YAML file")
    parser.add_argument("--model", default="yolo26n.pt", help="Initial weights or model name")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--project", default="runs/train")
    parser.add_argument("--name", default="custom-yolo")
    args = parser.parse_args()
    if not args.data.is_file():
        parser.error(f"Dataset YAML does not exist: {args.data}")
    set_seed(args.seed)
    try:
        from ultralytics import YOLO
    except ImportError as error:
        raise SystemExit("Install project requirements before training.") from error
    device = None if args.device == "auto" else args.device
    model = YOLO(args.model)
    result = model.train(
        data=str(args.data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        seed=args.seed,
        deterministic=True,
        project=args.project,
        name=args.name,
    )
    logger.info("Training finished: {}", result.save_dir)


if __name__ == "__main__":
    main()
