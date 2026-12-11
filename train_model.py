"""Train a pretrained YOLO segmentation model on the crack dataset."""

import os
from pathlib import Path

from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent
DATA_YAML = ROOT / "dataset" / "data.yaml"


def main() -> None:
    if not DATA_YAML.is_file():
        raise FileNotFoundError(f"Dataset config not found: {DATA_YAML}")

    # Nano is a practical starting point for CPU training. It is much lighter
    # than YOLOv8s-seg while still starting from pretrained segmentation weights.
    model = YOLO("yolov8n-seg.pt")
    model.train(
        data=str(DATA_YAML),
        imgsz=512,
        epochs=50,
        batch=4,
        device="cpu",
        workers=min(4, os.cpu_count() or 1),
        patience=12,
        project=str(ROOT / "runs" / "segment"),
        name="crack_yolov8n_cpu",
        pretrained=True,
        cache=False,
        amp=False,
        plots=True,
        seed=42,
        deterministic=False,
    )


if __name__ == "__main__":
    main()
