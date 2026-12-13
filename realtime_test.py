"""" Test the trained model in real-time """

from pathlib import Path

from ultralytics import YOLO


model_path = "./runs/segment/crack_yolov8s_gpu/weights/best.pt"

model = YOLO(str(model_path))
model.predict(source=0, show=True, imgsz=640, conf=0.5)
