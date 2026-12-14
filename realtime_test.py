"""Run the trained crack model on the laptop webcam."""

from pathlib import Path

from ultralytics import YOLO


MODEL_PATH = "./runs/segment/crack_yolov8s_gpu/weights/best.pt"

model = YOLO(MODEL_PATH)
model.predict(source=0, show=True, imgsz=640, conf=0.5)
