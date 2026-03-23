"""
Export YOLO11 model to ONNX format for optimized inference.
Usage: python export_onnx.py --model yolo11n.pt --output weights/yolo11n.onnx
"""

import argparse
from pathlib import Path
from ultralytics import YOLO


def export(model_path: str, output_path: str, imgsz: int = 640):
    print(f"Loading model: {model_path}")
    model = YOLO(model_path)

    print(f"Exporting to ONNX (imgsz={imgsz})...")
    model.export(format="onnx", imgsz=imgsz)

    default_output = Path(model_path).with_suffix(".onnx")
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    if default_output.exists() and str(default_output) != str(target):
        default_output.rename(target)

    print(f"ONNX model saved to: {target}")
    print(f"File size: {target.stat().st_size / 1024 / 1024:.1f} MB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export YOLO11 to ONNX")
    parser.add_argument("--model", default="yolo11n.pt", help="PyTorch model path")
    parser.add_argument("--output", default="weights/yolo11n.onnx", help="ONNX output path")
    parser.add_argument("--imgsz", type=int, default=640, help="Input image size")
    args = parser.parse_args()
    export(args.model, args.output, args.imgsz)
