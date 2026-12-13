"""Train a pretrained YOLO segmentation model on the crack dataset."""

import os
from pathlib import Path

from ultralytics import YOLO


DATA_YAML = "./dataset/data.yaml"


def main():
    
    # cpu training
    # nano model suitable for cpu training
    
    model = YOLO("yolo_models/yolov8n-seg.pt")
    model.train(
        data=str(DATA_YAML),
        imgsz=512,
        epochs=50,
        batch=4,
        device="cpu",
        workers=min(4, os.cpu_count() or 1),
        patience=12,
        project=str("./runs/segment"),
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
