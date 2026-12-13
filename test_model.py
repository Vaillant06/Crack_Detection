""" Test the trained model against sample images """

from pathlib import Path

from ultralytics import YOLO


model = YOLO("./runs/segment/crack_yolov8s_gpu/weights/best.pt")
model.predict(source="./sample_test_images", imgsz=512, conf=0.5, save=True)
