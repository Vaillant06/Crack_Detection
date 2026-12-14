"""Run the trained model on the prepared sample images."""

from pathlib import Path

from ultralytics import YOLO


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
MODEL_PATH = PROJECT_ROOT / "crack_yolov8s_gpu_best.pt"
SAMPLE_IMAGES = SCRIPT_DIR / "sample_test_images"

model = YOLO(str(MODEL_PATH))
model.predict(
    source=str(SAMPLE_IMAGES),
    imgsz=512,
    conf=0.5,
    save=True,
    project=str(SCRIPT_DIR / "runs" / "segment"),
    name="predict",
)
