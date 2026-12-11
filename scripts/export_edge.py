"""Export an Ultralytics checkpoint for an edge device profile."""

import argparse
from pathlib import Path

import yaml
from loguru import logger

FORMATS = {"onnx", "engine", "ncnn", "openvino"}


def main() -> None:
    """Load a hardware profile and invoke the matching Ultralytics exporter."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, help="Name or path to a device profile YAML")
    parser.add_argument("--weights", help="Override the model checkpoint from the profile")
    parser.add_argument("--format", choices=sorted(FORMATS), help="Override profile export format")
    parser.add_argument("--imgsz", type=int, help="Override profile input image size")
    parser.add_argument("--half", action="store_true", help="Enable FP16 where supported")
    parser.add_argument("--int8", action="store_true", help="Enable INT8 calibration")
    parser.add_argument("--data", type=Path, help="Calibration data YAML, required for INT8")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or Jetson CUDA device")
    parser.add_argument("--output", type=Path, default=Path("weights/edge"))
    args = parser.parse_args()

    profile_path = Path(args.profile)
    if not profile_path.is_file():
        profile_path = Path("configs/device_profiles") / f"{args.profile}.yaml"
    with profile_path.open("r", encoding="utf-8") as file:
        profile = yaml.safe_load(file)
    model_path = args.weights or profile["model"]
    model_format = args.format or profile["format"]
    imgsz = args.imgsz or int(profile["imgsz"])
    half = args.half or bool(profile.get("half", False))
    int8 = args.int8 or bool(profile.get("int8", False))
    if model_format not in FORMATS:
        parser.error(f"Unsupported edge export format: {model_format}")
    if imgsz < 32:
        parser.error("--imgsz must be >= 32")
    if int8 and args.data is None:
        parser.error("--data is required for INT8 calibration")
    if args.data is not None and not args.data.is_file():
        parser.error(f"Calibration dataset YAML does not exist: {args.data}")
    if model_format == "engine" and args.device == "cpu":
        parser.error("TensorRT export requires a CUDA-enabled Jetson/device")

    try:
        from ultralytics import YOLO

        model = YOLO(model_path)
        export_args = {
            "format": model_format,
            "imgsz": imgsz,
            "half": half,
            "int8": int8,
        }
        if int8 and args.data is not None:
            export_args["data"] = str(args.data)
        if args.device != "auto":
            export_args["device"] = args.device
        result = model.export(**export_args)
    except Exception as error:
        raise SystemExit(f"Edge export failed for {model_path}: {error}") from error
    args.output.mkdir(parents=True, exist_ok=True)
    output = Path(result)
    logger.info(
        "Exported {} ({}) at imgsz={} to {}",
        profile.get("name", profile_path.stem),
        model_format,
        imgsz,
        output,
    )


if __name__ == "__main__":
    main()
