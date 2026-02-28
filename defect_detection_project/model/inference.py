"""Standalone inference utility for YOLOv8 defect detection."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run inference with trained best.pt")
    parser.add_argument("--image", required=True, help="Path to an input image")
    parser.add_argument("--weights", default=str(Path(__file__).parent / "best.pt"))
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--output", default="prediction.jpg", help="Output image path")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    image_path = Path(args.image)
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    model = YOLO(args.weights)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    results = model.predict(
        source=str(image_path),
        conf=args.conf,
        imgsz=640,
        device=device,
        verbose=False,
    )

    result = results[0]
    for box in result.boxes:
        cls_id = int(box.cls.item())
        conf = float(box.conf.item())
        x1, y1, x2, y2 = [round(v, 2) for v in box.xyxy[0].tolist()]
        label = model.names.get(cls_id, str(cls_id))
        print({"defect_type": label, "confidence": round(conf, 4), "bbox": [x1, y1, x2, y2]})

    annotated = result.plot()
    cv2.imwrite(args.output, annotated)
    print(f"Annotated image saved to: {args.output}")


if __name__ == "__main__":
    main()
