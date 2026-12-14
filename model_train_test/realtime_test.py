"""Run the trained crack model on the laptop webcam."""

from pathlib import Path

from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "crack_yolov8s_gpu_best.pt"

model = YOLO(str(MODEL_PATH))
model.predict(source=0, show=True, imgsz=640, conf=0.5)
