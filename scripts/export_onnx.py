"""Export an Ultralytics checkpoint to ONNX."""

import argparse

from yolo_rt.export import export_onnx


def main() -> None:
    """Parse ONNX export options and report the produced file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", default="yolo26n.pt")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--dynamic", action="store_true")
    parser.add_argument("--simplify", action="store_true")
    args = parser.parse_args()
    output_path = export_onnx(
        args.weights,
        imgsz=args.imgsz,
        opset=args.opset,
        dynamic=args.dynamic,
        simplify=args.simplify,
    )
    print(f"Exported ONNX model: {output_path}")


if __name__ == "__main__":
    main()
