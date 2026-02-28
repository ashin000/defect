"""Training script for YOLOv8 defect detection model."""

from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO
import torch


DEFAULT_CLASSES = ["crack", "scratch", "misalignment", "missing_part"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train YOLOv8 on custom defect dataset")
    parser.add_argument("--data", required=True, help="Path to dataset YAML")
    parser.add_argument("--model", default="yolov8n.pt", help="Base model checkpoint")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--project", default="runs/defect")
    parser.add_argument("--name", default="yolov8_defect")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    model = YOLO(args.model)
    results = model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        project=args.project,
        name=args.name,
        pretrained=True,
        device="0" if torch.cuda.is_available() else "cpu",
        cache=True,
        workers=4,
    )

    best_path = Path(results.save_dir) / "weights" / "best.pt"
    target = Path(__file__).resolve().parent / "best.pt"
    if best_path.exists():
        target.write_bytes(best_path.read_bytes())
        print(f"Best model copied to: {target}")
    else:
        print("Training finished, but best.pt was not found in expected location.")


if __name__ == "__main__":
    main()
