"""Train the crack segmentation model with a CPU or GPU profile."""

import os
from pathlib import Path

from ultralytics import YOLO


SCRIPT_DIR = Path(__file__).resolve().parent
DATA_YAML = SCRIPT_DIR / "dataset" / "data.yaml"

# Change this to "gpu" to use the GPU model and settings below.
ACTIVE_PROFILE = "cpu"

PROFILES = {
    "cpu": {
        "model": SCRIPT_DIR / "yolo_models" / "yolov8n-seg.pt",
        "params": {
            "imgsz": 512,
            "epochs": 50,
            "batch": 4,
            "device": "cpu",
            "workers": min(4, os.cpu_count() or 1),
            "patience": 12,
            "name": "crack_yolov8n_cpu",
            "amp": False,
        },
    },
    "gpu": {
        "model": SCRIPT_DIR / "yolo_models" / "yolov8s-seg.pt",
        "params": {
            "imgsz": 640,
            "epochs": 100,
            "batch": -1,  # Let Ultralytics choose a batch size for available GPU memory.
            "device": 0,
            "workers": 8,
            "patience": 20,
            "name": "crack_yolov8s_gpu",
            "amp": True,
        },
    },
}


def main():
    profile = PROFILES[ACTIVE_PROFILE]
    model = YOLO(str(profile["model"]))
    model.train(
        data=str(DATA_YAML),
        project=str(SCRIPT_DIR / "runs" / "segment"),
        pretrained=True,
        cache=False,
        plots=True,
        seed=42,
        deterministic=False,
        **profile["params"],
    )


if __name__ == "__main__":
    main()
