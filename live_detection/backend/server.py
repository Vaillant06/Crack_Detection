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
data = {"input": None, "sequence": 0, "jpeg": None, "current": 0, "total": 0, "seen": set(), "session": 1}
lock = threading.Lock()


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
        if frame is None or sequence == last_sequence:
            time.sleep(0.005)
            continue

        last_sequence = sequence
        height, width = frame.shape[:2]
        if width > max_width:
            frame = cv2.resize(frame, (max_width, round(height * max_width / width)))

        result = model.track(
            frame, imgsz=imgsz, conf=0.5, persist=True, tracker="bytetrack.yaml", verbose=False
        )[0]
        count = len(result.boxes) if result.boxes is not None else 0
        encoded_ok, encoded = cv2.imencode(
            ".jpg", result.plot(masks=True, boxes=True), [cv2.IMWRITE_JPEG_QUALITY, 75]
        )
        if not encoded_ok:
            continue

        with lock:
            data["jpeg"] = encoded.tobytes()
            data["current"] = count
            if session == data["session"] and result.boxes is not None and result.boxes.id is not None:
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
                counts = {"current": data["current"], "cumulative": data["total"]}
            send_json(self, counts)
        elif self.path == "/history":
            with lock:
                rows = list(history)
            send_json(self, rows)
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
        if self.path == "/reset-session":
            with lock:
                data["total"] = 0
                data["seen"].clear()
                data["session"] += 1
            send_json(self, {"cumulative": 0})
            return

        if self.path == "/save-session":
            with lock:
                session = {
                    "session_id": history[-1]["session_id"] + 1 if history else 1,
                    "timestamp": datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S"),
                    "total_cracks": data["total"],
                }
                history.append(session)
                data["total"] = 0
                data["seen"].clear()
                data["session"] += 1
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
