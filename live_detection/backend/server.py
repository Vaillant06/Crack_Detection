import argparse
import json
import threading
import time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
from ultralytics import YOLO


BACKEND_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BACKEND_DIR.parents[1]
FRONTEND_DIR = PROJECT_ROOT / "live_detection" / "frontend"
MODEL_PATH = PROJECT_ROOT / "runs/segment/crack_yolov8s_gpu/weights/best.pt"
HISTORY_PATH = BACKEND_DIR / "session_history.json"
try:
    history = json.loads(HISTORY_PATH.read_text())
except (FileNotFoundError, json.JSONDecodeError):
    history = []
data = {
    "input": None, "sequence": 0, "jpeg": None, "current": 0, "total": 0,
    "seen": set(), "session": 1, "active": False, "started_at": None,
    "ended_at": None, "duration_minutes": None,
}
lock = threading.Lock()
settings = {
    "confidence": 0.5,
    "show_boxes": True,
    "show_masks": True,
    "show_confidence": False,
    "show_ids": True,
}


def capture(source):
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


def detect(model, imgsz, max_width):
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
        if result.boxes is not None and len(result.boxes):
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
                    annotated, label, (x1 + 4, y1 - baseline - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA,
                )
        encoded_ok, encoded = cv2.imencode(
            ".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 75]
        )
        if not encoded_ok:
            continue

        with lock:
            data["jpeg"] = encoded.tobytes()
            data["current"] = count
            if data["active"] and session == data["session"] and result.boxes is not None and result.boxes.id is not None:
                new_ids = {int(value) for value in result.boxes.id.tolist()} - data["seen"]
                data["seen"].update(new_ids)
                data["total"] += len(new_ids)


def send_json(handler, value):
    body = json.dumps(value).encode()
    handler.send_response(200)
    handler.send_header("Content-Type", "application/json")
    handler.send_header("Content-Length", str(len(body)))
    handler.send_header("Cache-Control", "no-store")
    handler.end_headers()
    handler.wfile.write(body)


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path in ("/", "/index.html"):
            page = (FRONTEND_DIR / "index.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(page)))
            self.end_headers()
            self.wfile.write(page)
        elif self.path in ("/style.css", "/script.js"):
            asset_name = self.path.lstrip("/")
            asset_path = FRONTEND_DIR / asset_name
            content_type = "text/css" if asset_name.endswith(".css") else "application/javascript"
            asset = asset_path.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(asset)))
            self.end_headers()
            self.wfile.write(asset)
        elif self.path == "/status":
            with lock:
                counts = {
                    "current": data["current"],
                    "cumulative": data["total"],
                    "active": data["active"],
                    "started_at": data["started_at"],
                    "ended_at": data["ended_at"],
                    "duration_minutes": data["duration_minutes"],
                }
            send_json(self, counts)
        elif self.path == "/history":
            with lock:
                rows = list(history)
            send_json(self, rows)
        elif self.path == "/settings":
            with lock:
                current_settings = settings.copy()
            send_json(self, current_settings)
        elif self.path == "/stream":
            self.send_response(200)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.end_headers()
            try:
                while True:
                    with lock:
                        frame = data["jpeg"]
                    if frame:
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + frame + b"\r\n")
                        self.wfile.flush()
                    time.sleep(0.05)
            except (BrokenPipeError, ConnectionResetError):
                pass
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path == "/settings":
            try:
                size = int(self.headers.get("Content-Length", "0"))
                values = json.loads(self.rfile.read(size))
                confidence = float(values["confidence"])
                show_boxes = values["show_boxes"]
                show_masks = values["show_masks"]
                show_confidence = values["show_confidence"]
                show_ids = values["show_ids"]
                if (
                    not 0 <= confidence <= 1
                    or not all(isinstance(value, bool) for value in (
                        show_boxes, show_masks, show_confidence, show_ids
                    ))
                ):
                    raise ValueError
            except (KeyError, TypeError, ValueError):
                self.send_error(400, "Invalid inference settings")
                return

            with lock:
                settings.update({
                    "confidence": confidence,
                    "show_boxes": show_boxes,
                    "show_masks": show_masks,
                    "show_confidence": show_confidence,
                    "show_ids": show_ids,
                })
                current_settings = settings.copy()
            send_json(self, current_settings)
            return

        if self.path == "/start-session":
            with lock:
                if data["active"]:
                    self.send_error(409, "A session is already running")
                    return
                data["total"] = 0
                data["seen"].clear()
                data["session"] += 1
                data["active"] = True
                data["started_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
                data["ended_at"] = None
                data["duration_minutes"] = None
                started_at = data["started_at"]
            send_json(self, {"active": True, "started_at": started_at})
            return

        if self.path == "/reset-session":
            with lock:
                if not data["active"]:
                    self.send_error(409, "Start a session before resetting it")
                    return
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
            send_json(self, {
                "cumulative": 0,
                "ended_at": ended_at_text,
                "duration_minutes": duration_minutes,
            })
            return

        if self.path == "/save-session":
            with lock:
                if not data["active"]:
                    self.send_error(409, "Start a session before saving it")
                    return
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

            send_json(self, session)
            return

        self.send_error(404)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, help="IP Webcam URL, e.g. http://PHONE_IP:8080/video")
    parser.add_argument("--imgsz", type=int, default=512)
    parser.add_argument("--width", type=int, default=640)
    args = parser.parse_args()

    model = YOLO(str(MODEL_PATH))
    threading.Thread(target=capture, args=(args.source,), daemon=True).start()
    threading.Thread(target=detect, args=(model, args.imgsz, args.width), daemon=True).start()

    print("View the feed at http://localhost:8000")
    ThreadingHTTPServer(("0.0.0.0", 8000), Handler).serve_forever()


if __name__ == "__main__":
    main()
