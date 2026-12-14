import argparse
import asyncio
import json
import os
import threading
import time
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path

import cv2
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, StrictBool
from ultralytics import YOLO


BACKEND_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BACKEND_DIR.parents[1]
DIST_DIR = BACKEND_DIR.parent / "frontend" / "dist"
MODEL_PATH = PROJECT_ROOT / "crack_yolov8s_gpu_best.pt"
HISTORY_PATH = BACKEND_DIR / "session_history.json"


def load_history() -> list[dict]:
    """Load saved session history from disk, returning an empty list on error."""
    try:
        loaded = json.loads(HISTORY_PATH.read_text())
        return loaded if isinstance(loaded, list) else []
    except (FileNotFoundError, json.JSONDecodeError):
        return []


history = load_history()
data = {
    "input": None,
    "sequence": 0,
    "jpeg": None,
    "current": 0,
    "total": 0,
    "seen": set(),
    "session": 1,
    "active": False,
    "started_at": None,
    "ended_at": None,
    "duration_minutes": None,
}
lock = threading.Lock()
settings = {
    "confidence": 0.5,
    "show_boxes": True,
    "show_masks": True,
    "show_confidence": True,
    "show_ids": True,
}
runtime_config = {
    "source": os.environ.get("LIVE_DETECTION_SOURCE"),
    "imgsz": int(os.environ.get("LIVE_DETECTION_IMGSZ", "512")),
    "width": int(os.environ.get("LIVE_DETECTION_WIDTH", "640")),
    "started": False,
}
startup_lock = threading.Lock()


class DetectionSettings(BaseModel):
    """Validated payload for updating live inference settings."""

    confidence: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    show_boxes: StrictBool
    show_masks: StrictBool
    show_confidence: StrictBool
    show_ids: StrictBool


def no_store_json(payload) -> JSONResponse:
    """Return a JSONResponse with Cache-Control: no-store."""
    return JSONResponse(content=payload, headers={"Cache-Control": "no-store"})


def capture(source):
    """Continuously read frames from the IP Webcam stream and reconnect if lost."""
    while True:
        camera = cv2.VideoCapture(source)
        if not camera.isOpened():
            print("Cannot connect to IP Webcam. Retrying...")
            time.sleep(3)
            continue

        print("Connected to IP Webcam.")
        while True:
            ok, frame = camera.read()
            if not ok:
                break
            with lock:
                data["input"] = frame
                data["sequence"] += 1
        camera.release()
        print("Camera stream lost. Reconnecting...")


def draw_labels(annotated, result, current_settings: dict):
    """Render crack labels, optional tracker IDs, and confidence scores."""
    if result.boxes is None or not len(result.boxes):
        return annotated

    boxes = result.boxes.cpu()
    ids = boxes.id.tolist() if boxes.id is not None else [None] * len(boxes)
    for coords, class_id, score, track_id in zip(
        boxes.xyxy.tolist(), boxes.cls.tolist(), boxes.conf.tolist(), ids
    ):
        name = result.names[int(class_id)]
        parts = [name]
        if current_settings["show_ids"] and track_id is not None:
            parts.append(f"ID {int(track_id)}")
        if current_settings["show_confidence"]:
            parts.append(f"{score:.2f}")
        label = " · ".join(parts)
        x1, y1 = int(coords[0]), int(coords[1])
        (label_width, label_height), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
        )
        top = max(0, y1 - label_height - baseline - 6)
        cv2.rectangle(
            annotated, (x1, top), (x1 + label_width + 8, y1), (37, 99, 235), -1
        )
        cv2.putText(
            annotated,
            label,
            (x1 + 4, y1 - baseline - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    return annotated


def detect(model, imgsz: int, max_width: int):
    """Run YOLOv8 segmentation and ByteTrack tracking on the latest captured frame."""
    last_sequence = -1
    while True:
        with lock:
            frame, sequence = data["input"], data["sequence"]
            session = data["session"]
            current_settings = settings.copy()
        if frame is None or sequence == last_sequence:
            time.sleep(0.005)
            continue

        last_sequence = sequence
        height, width = frame.shape[:2]
        if width > max_width:
            frame = cv2.resize(frame, (max_width, round(height * max_width / width)))

        result = model.track(
            frame,
            imgsz=imgsz,
            conf=current_settings["confidence"],
            persist=True,
            tracker="bytetrack.yaml",
            verbose=False,
        )[0]
        count = len(result.boxes) if result.boxes is not None else 0
        annotated = result.plot(
            masks=current_settings["show_masks"],
            boxes=current_settings["show_boxes"],
            labels=False,
            conf=False,
        )
        draw_labels(annotated, result, current_settings)

        encoded_ok, encoded = cv2.imencode(
            ".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 75]
        )
        if not encoded_ok:
            continue

        with lock:
            data["jpeg"] = encoded.tobytes()
            data["current"] = count
            if (
                data["active"]
                and session == data["session"]
                and result.boxes is not None
                and result.boxes.id is not None
            ):
                new_ids = {int(value) for value in result.boxes.id.tolist()} - data["seen"]
                data["seen"].update(new_ids)
                data["total"] += len(new_ids)


def start_workers(source, imgsz: int, max_width: int):
    """Load the YOLO model and launch capture and detection background threads once."""
    with startup_lock:
        if runtime_config["started"]:
            return
        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"Model weights not found: {MODEL_PATH}")
        model = YOLO(str(MODEL_PATH))
        threading.Thread(target=capture, args=(source,), daemon=True).start()
        threading.Thread(target=detect, args=(model, imgsz, max_width), daemon=True).start()
        runtime_config["started"] = True


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Start background camera/detection workers on server startup when configured."""
    if runtime_config["source"]:
        start_workers(
            runtime_config["source"],
            runtime_config["imgsz"],
            runtime_config["width"],
        )
    yield


app = FastAPI(title="WallSpect Live Detection", lifespan=lifespan)


@app.get("/health")
def health():
    """Return service health and stream readiness."""
    with lock:
        stream_ready = data["jpeg"] is not None
    return no_store_json({
        "status": "ok",
        "model_exists": MODEL_PATH.exists(),
        "stream_ready": stream_ready,
    })


@app.get("/status")
def get_status():
    """Return current frame count, session totals, and timing state."""
    with lock:
        counts = {
            "current": data["current"],
            "cumulative": data["total"],
            "active": data["active"],
            "started_at": data["started_at"],
            "ended_at": data["ended_at"],
            "duration_minutes": data["duration_minutes"],
        }
    return no_store_json(counts)


@app.get("/history")
def get_history():
    """Return saved session history entries."""
    with lock:
        rows = list(history)
    return no_store_json(rows)


@app.get("/settings")
def get_settings():
    """Return current live detection and overlay settings."""
    with lock:
        current_settings = settings.copy()
    return no_store_json(current_settings)


@app.post("/settings")
def update_settings(payload: DetectionSettings):
    """Validate and update live detection and overlay settings."""
    with lock:
        settings.update({
            "confidence": float(payload.confidence),
            "show_boxes": payload.show_boxes,
            "show_masks": payload.show_masks,
            "show_confidence": payload.show_confidence,
            "show_ids": payload.show_ids,
        })
        current_settings = settings.copy()
    return no_store_json(current_settings)


@app.post("/start-session")
def start_session():
    """Begin a new cumulative crack counting session."""
    with lock:
        if data["active"]:
            raise HTTPException(status_code=409, detail="A session is already running")
        data["total"] = 0
        data["seen"].clear()
        data["session"] += 1
        data["active"] = True
        data["started_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
        data["ended_at"] = None
        data["duration_minutes"] = None
        started_at = data["started_at"]
    return no_store_json({"active": True, "started_at": started_at})


@app.post("/reset-session")
def reset_session():
    """Stop the active session and discard its cumulative count without saving."""
    with lock:
        if not data["active"]:
            raise HTTPException(status_code=409, detail="Start a session before resetting it")
        ended_at = datetime.now().astimezone()
        started_at = datetime.fromisoformat(data["started_at"])
        duration_minutes = round((ended_at - started_at).total_seconds() / 60, 2)
        data["total"] = 0
        data["seen"].clear()
        data["session"] += 1
        data["active"] = False
        data["started_at"] = None
        data["ended_at"] = ended_at.isoformat(timespec="seconds")
        data["duration_minutes"] = duration_minutes
        ended_at_text = data["ended_at"]
    return no_store_json({
        "cumulative": 0,
        "ended_at": ended_at_text,
        "duration_minutes": duration_minutes,
    })


@app.post("/save-session")
def save_session():
    """Stop the active session, append it to history, and persist to disk."""
    with lock:
        if not data["active"]:
            raise HTTPException(status_code=409, detail="Start a session before saving it")
        ended_at = datetime.now().astimezone()
        started_at = datetime.fromisoformat(data["started_at"])
        session = {
            "session_id": history[-1]["session_id"] + 1 if history else 1,
            "start_time": data["started_at"],
            "end_time": ended_at.isoformat(timespec="seconds"),
            "duration_minutes": round((ended_at - started_at).total_seconds() / 60, 2),
            "total_cracks": data["total"],
        }
        history.append(session)
        data["total"] = 0
        data["seen"].clear()
        data["session"] += 1
        data["active"] = False
        data["started_at"] = None
        data["ended_at"] = session["end_time"]
        data["duration_minutes"] = session["duration_minutes"]
        temporary_file = HISTORY_PATH.with_suffix(".tmp")
        temporary_file.write_text(json.dumps(history, indent=2))
        temporary_file.replace(HISTORY_PATH)
    return no_store_json(session)


async def mjpeg_generator(request: Request):
    """Yield annotated frames as an MJPEG multipart stream until client disconnects."""
    try:
        while True:
            if await request.is_disconnected():
                break
            with lock:
                frame = data["jpeg"]
            if frame:
                yield (
                    b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
                    + frame
                    + b"\r\n"
                )
            await asyncio.sleep(0.05)
    except asyncio.CancelledError:
        return


@app.get("/stream")
def video_stream(request: Request):
    """Stream the live annotated camera feed as multipart/x-mixed-replace."""
    return StreamingResponse(
        mjpeg_generator(request),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-store"},
    )


if DIST_DIR.exists():
    app.mount("/", StaticFiles(directory=DIST_DIR, html=True), name="frontend")
else:
    @app.get("/")
    def frontend_dev_notice():
        return HTMLResponse(
            "<h2>WallSpect Live Detection</h2><p>Start the React dev server from "
            "<code>live_detection/frontend</code> with <code>npm run dev</code>, "
            "or build it with <code>npm run build</code> to serve it here.</p>"
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source",
        required=True,
        help="IP Webcam URL, e.g. http://PHONE_IP:8080/video",
    )
    parser.add_argument("--imgsz", type=int, default=512)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    runtime_config["source"] = args.source
    runtime_config["imgsz"] = args.imgsz
    runtime_config["width"] = args.width

    print(f"View the feed at http://localhost:{args.port}")
    uvicorn.run(app, host="0.0.0.0", port=args.port)


if __name__ == "__main__":
    main()
