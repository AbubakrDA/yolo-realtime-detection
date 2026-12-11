"""Run model benchmarks from the command line."""

import argparse
import json
from pathlib import Path

from yolo_rt.benchmark import BenchmarkRunner
from yolo_rt.config import load_settings
from yolo_rt.utils import list_images


def main() -> None:
    """Parse benchmark settings and save CSV plus a reproducibility manifest."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path, required=True, help="Image, image folder, or video file"
    )
    parser.add_argument(
        "--models", nargs="+", default=None, help="Model paths or Ultralytics names"
    )
    parser.add_argument("--formats", nargs="+", choices=["pytorch", "onnx"], default=["pytorch"])
    parser.add_argument("--dataset-yaml", type=Path)
    parser.add_argument("--warmup", type=int)
    parser.add_argument("--runs", type=int)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--imgsz", type=int)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"])
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    args = parser.parse_args()

    settings = load_settings(args.config)
    models = args.models or [settings.default_model]
    warmup = args.warmup if args.warmup is not None else settings.benchmark.warmup_runs
    runs = args.runs if args.runs is not None else settings.benchmark.timed_runs
    output_dir = args.output_dir or settings.benchmark.output_dir
    config = settings.inference.model_copy(
        update={
            "imgsz": args.imgsz if args.imgsz is not None else settings.inference.imgsz,
            "device": args.device if args.device is not None else settings.inference.device,
        }
    )
    runner = BenchmarkRunner(warmup_runs=warmup, timed_runs=runs, seed=settings.benchmark.seed)
    rows = []
    for model_path in models:
        for model_format in args.formats:
            rows.append(
                runner.run(
                    model_path,
                    args.source,
                    config.model_copy(update={"model_path": model_path}),
                    model_format=model_format,
                    dataset_yaml=args.dataset_yaml,
                )
            )
    csv_path, metadata_path = runner.save(
        rows,
        output_dir,
        {
            "models": models,
            "formats": args.formats,
            "source": str(args.source),
            "warmup_runs": warmup,
            "timed_runs": runs,
            "inference": config.model_dump(mode="json"),
            "dataset_yaml": str(args.dataset_yaml) if args.dataset_yaml else None,
            "source_image_count": len(list_images(args.source)),
        },
    )
    print(json.dumps({"csv": str(csv_path), "metadata": str(metadata_path)}, indent=2))


if __name__ == "__main__":
    main()
