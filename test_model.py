"""Run the trained model on the prepared sample images."""

from pathlib import Path

from ultralytics import YOLO


MODEL_PATH = "./runs/segment/crack_yolov8s_gpu/weights/best.pt"
SAMPLE_IMAGES = "./sample_test_images"

model = YOLO(MODEL_PATH)
model.predict(source=str(SAMPLE_IMAGES), imgsz=512, conf=0.5, save=True)
