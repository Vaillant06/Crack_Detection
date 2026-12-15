import math
import os
import shutil
import subprocess
import tempfile
import threading
import uuid
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from ultralytics import YOLO

try:
    import imageio_ffmpeg
except ImportError:
    imageio_ffmpeg = None

APP_DIR = Path(__file__).resolve().parent
UPLOAD_APP_DIR = APP_DIR.parent
PROJECT_ROOT = UPLOAD_APP_DIR.parent
MODEL_PATH = Path(os.environ.get("MODEL_PATH") or (PROJECT_ROOT / "crack_yolov8s_gpu_best.pt"))
DIST_DIR = UPLOAD_APP_DIR / "frontend" / "dist"
RESULTS_DIR = UPLOAD_APP_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)
MAX_UPLOAD_BYTES = 100 * 1024 * 1024
MAX_VIDEO_SECONDS = 180
MAX_VIDEO_FRAMES = 5400
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}

app = FastAPI(title="WallSpect Image and Video Detection")
app.mount("/results", StaticFiles(directory=RESULTS_DIR), name="results")
model = None
inference_lock = threading.Lock()


def get_model():
    global model
    if not MODEL_PATH.exists():
        raise HTTPException(status_code=503, detail=f"Model weights not found: {MODEL_PATH}")
    if model is None:
        model = YOLO(str(MODEL_PATH))
    return model


def cleanup_old_results():
    expiry = datetime.now().timestamp() - timedelta(hours=24).total_seconds()
    for path in RESULTS_DIR.iterdir():
        if path.is_file() and path.stat().st_mtime < expiry:
            path.unlink(missing_ok=True)


def store_upload(upload: UploadFile, allowed_extensions: set[str]) -> Path:
    extension = Path(upload.filename or "").suffix.lower()
    if extension not in allowed_extensions:
        raise HTTPException(status_code=415, detail="Unsupported file type")
    temp_path = Path(tempfile.gettempdir()) / f"wallspect-upload-{uuid.uuid4().hex}{extension}"
    size = 0
    try:
        with temp_path.open("wb") as target:
            while chunk := upload.file.read(1024 * 1024):
                size += len(chunk)
                if size > MAX_UPLOAD_BYTES:
                    raise HTTPException(status_code=413, detail="File exceeds the 100 MB upload limit")
                target.write(chunk)
    except Exception:
        temp_path.unlink(missing_ok=True)
        raise
    return temp_path


def draw_labels(image, result, show_confidence: bool, show_ids: bool, image_mode=False):
    boxes = result.boxes
    if boxes is None or not len(boxes):
        return image
    boxes = boxes.cpu()
    ids = boxes.id.tolist() if boxes.id is not None else [None] * len(boxes)
    for index, (coords, class_id, score, track_id) in enumerate(zip(
        boxes.xyxy.tolist(), boxes.cls.tolist(), boxes.conf.tolist(), ids
    ), start=1):
        class_name = result.names[int(class_id)]
        parts = [class_name]
        if show_ids:
            if track_id is not None:
                parts.append(f"ID {int(track_id)}")
            elif image_mode:
                parts.append(f"#{index}")
        if show_confidence:
            parts.append(f"{score:.2f}")
        label = " · ".join(parts)
        x1, y1 = int(coords[0]), int(coords[1])
        (text_width, text_height), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1
        )
        label_top = max(0, y1 - text_height - baseline - 8)
        label_bottom = max(y1, text_height + baseline + 8) if label_top == 0 else y1
        cv2.rectangle(image, (x1, label_top), (x1 + text_width + 10, label_bottom), (37, 99, 235), -1)
        text_y = label_bottom - baseline - 4
        cv2.putText(image, label, (x1 + 5, text_y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return image


def annotated_frame(result, show_boxes, show_masks, show_confidence, show_ids, image_mode=False):
    frame = result.plot(masks=show_masks, boxes=show_boxes, labels=False, conf=False)
    return draw_labels(frame, result, show_confidence, show_ids, image_mode)


def validate_confidence(confidence):
    if not 0.01 <= confidence <= 0.99:
        raise HTTPException(status_code=400, detail="Confidence must be between 1% and 99%")


@app.get("/api/health")
def health():
    return {"status": "ok", "model_exists": MODEL_PATH.exists()}


@app.post("/api/detect/image")
def detect_image(
    file: UploadFile = File(...),
    confidence: float = Form(0.5),
    show_boxes: bool = Form(True),
    show_masks: bool = Form(True),
    show_confidence: bool = Form(False),
    show_ids: bool = Form(True),
):
    validate_confidence(confidence)
    temp_path = store_upload(file, IMAGE_EXTENSIONS)
    try:
        raw = cv2.imdecode(np.fromfile(temp_path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if raw is None:
            raise HTTPException(status_code=400, detail="Could not read this image")
        cleanup_old_results()
        with inference_lock:
            result = get_model().predict(raw, conf=confidence, verbose=False)[0]
        output = annotated_frame(result, show_boxes, show_masks, show_confidence, show_ids, image_mode=True)
        name = f"{uuid.uuid4().hex}.jpg"
        if not cv2.imwrite(str(RESULTS_DIR / name), output):
            raise HTTPException(status_code=500, detail="Could not save the result image")
        return {
            "result_url": f"/results/{name}",
            "crack_count": len(result.boxes) if result.boxes is not None else 0,
            "media_type": "image",
        }
    finally:
        temp_path.unlink(missing_ok=True)
        file.file.close()


@app.post("/api/detect/video")
def detect_video(
    file: UploadFile = File(...),
    confidence: float = Form(0.5),
    show_boxes: bool = Form(True),
    show_masks: bool = Form(True),
    show_confidence: bool = Form(False),
    show_ids: bool = Form(True),
):
    validate_confidence(confidence)
    temp_path = store_upload(file, VIDEO_EXTENSIONS)
    result_id = uuid.uuid4().hex
    output_path = RESULTS_DIR / f"{result_id}.mp4"
    raw_output_path = RESULTS_DIR / f"{result_id}.tmp.mp4"
    capture = cv2.VideoCapture(str(temp_path))
    writer = None
    completed = False
    try:
        if not capture.isOpened():
            raise HTTPException(status_code=400, detail="Could not read this video")
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            fps = 25.0
        raw_frame_count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        frame_count = int(raw_frame_count) if math.isfinite(raw_frame_count) and raw_frame_count > 0 else 0
        if frame_count and frame_count / fps > MAX_VIDEO_SECONDS:
            raise HTTPException(status_code=413, detail="Video must be 3 minutes or shorter")
        if frame_count > MAX_VIDEO_FRAMES:
            raise HTTPException(status_code=413, detail="Video contains too many frames")

        cleanup_old_results()
        unique_ids = set()
        frame_index = 0
        with inference_lock:
            detector = get_model()
            tracker_list = getattr(getattr(detector, "predictor", None), "trackers", [])
            for tracker in tracker_list:
                tracker.reset()
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                frame_index += 1
                if frame_index > MAX_VIDEO_FRAMES:
                    raise HTTPException(status_code=413, detail="Video contains too many frames")
                if frame.shape[1] > 1280:
                    frame = cv2.resize(frame, (1280, round(frame.shape[0] * 1280 / frame.shape[1])))
                result = detector.track(frame, conf=confidence, persist=True, verbose=False)[0]
                rendered = annotated_frame(result, show_boxes, show_masks, show_confidence, show_ids)
                if writer is None:
                    height, width = rendered.shape[:2]
                    writer = cv2.VideoWriter(
                        str(raw_output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
                    )
                    if not writer.isOpened():
                        raise HTTPException(status_code=500, detail="Could not create the processed video")
                writer.write(rendered)
                if result.boxes is not None and result.boxes.id is not None:
                    unique_ids.update(int(value) for value in result.boxes.id.tolist())
        capture.release()
        if writer is not None:
            writer.release()
            writer = None
        if frame_index == 0:
            raise HTTPException(status_code=400, detail="This video contains no readable frames")
        try:
            ffmpeg_exe = (
                imageio_ffmpeg.get_ffmpeg_exe()
                if imageio_ffmpeg is not None
                else shutil.which("ffmpeg")
            )
            if not ffmpeg_exe:
                raise RuntimeError("Install imageio-ffmpeg or make ffmpeg available on PATH")
            subprocess.run(
                [
                    ffmpeg_exe, "-y", "-i", str(raw_output_path),
                    "-an", "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
                    "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
                    "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output_path),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
        except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
            detail = exc.stderr[-500:] if isinstance(exc, subprocess.CalledProcessError) and exc.stderr else str(exc)
            raise HTTPException(status_code=500, detail=f"Could not encode browser-ready video: {detail}") from exc
        raw_output_path.unlink(missing_ok=True)
        completed = True
        return {
            "result_url": f"/results/{output_path.name}",
            "crack_count": len(unique_ids),
            "frame_count": frame_index,
            "media_type": "video",
        }
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        temp_path.unlink(missing_ok=True)
        raw_output_path.unlink(missing_ok=True)
        file.file.close()
        if not completed:
            output_path.unlink(missing_ok=True)


if DIST_DIR.exists():
    app.mount("/", StaticFiles(directory=DIST_DIR, html=True), name="frontend")
else:
    @app.get("/")
    def frontend_dev_notice():
        return HTMLResponse(
            "<h2>WallSpect upload app</h2><p>Start the React dev server from "
            "<code>static_detection/frontend</code> with <code>npm run dev</code>, "
            "or build it with <code>npm run build</code> to serve it here.</p>"
        )
