#!/usr/bin/env python3
"""Fine-tune an Ultralytics YOLO model on a YOLO-format licence-plate dataset.

REQUIRES PYTORCH + ULTRALYTICS. Run on a torch machine if PyTorch is blocked
here. Plate datasets: Open Images V7 "Vehicle registration plate" class,
Roboflow Universe, Kaggle — check each licence; plates from your own country
give better results.

Usage:
  python train_plate_detector.py --data plates.yaml --model yolo11n --epochs 50
  # then export and register:
  yolo export model=runs/detect/train/weights/best.pt format=onnx
  python manage_models.py add --type plate_detector --name plates_v1 --weights best.onnx
"""

import argparse
import sys


def main():
    """Fine-tune a YOLO plate detector and point at the export step."""
    parser = argparse.ArgumentParser(description="Train a plate detector (needs PyTorch+Ultralytics).")
    parser.add_argument("--data", required=True, help="YOLO dataset YAML (plate class)")
    parser.add_argument("--model", default="yolo11n",
                        choices=["yolo11n", "yolo11s", "yolov8n", "yolov8s"])
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args()
    try:
        from ultralytics import YOLO
    except ImportError:
        print("Ultralytics + PyTorch required. Install on a torch machine:\n"
              "  pip install ultralytics\nthen re-run this script.")
        sys.exit(1)
    model = YOLO(args.model + ".pt")
    model.train(data=args.data, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch)
    print("Training done. Export with: yolo export model=<best.pt> format=onnx")
    print("Register with: python manage_models.py add --type plate_detector --name plates_v1 --weights <best.onnx>")


if __name__ == "__main__":
    main()