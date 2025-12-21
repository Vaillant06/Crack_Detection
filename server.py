from flask import Flask, Response, jsonify
from flask_cors import CORS
from ultralytics import YOLO
import numpy as np
import cv2
import threading
import time
import math
import json
import os
import traceback

# ==================================================
# CONFIG
# ==================================================
STREAM_URL = "http://10.246.215.219:8080/stream.mjpeg"  # Screen Stream URL
MODEL_PATH = "best.pt"

CENTER_DISTANCE_THRESHOLD = 80
ACTIVE_TTL = 3.0
YOLO_INTERVAL = 0.7  # lower = faster (don’t go below 0.5)

# Crop values to remove DJI UI (tune once)
CROP_TOP = 100
CROP_BOTTOM = 800
CROP_LEFT = 50
CROP_RIGHT = 1200

PERSIST_FILE = "cumulative_stats.json"

# ==================================================
# INIT
# ==================================================
model = YOLO(MODEL_PATH)
model.fuse()

app = Flask(__name__)
CORS(app)

lock = threading.Lock()

latest_frame = None
latest_boxes = []
latest_masks = []
latest_count = 0
latest_severity = "None"

active_cracks = {}
next_crack_id = 1


# ==================================================
# PERSISTENT STORAGE
# ==================================================
def load_persistent_stats():
    if not os.path.exists(PERSIST_FILE):
        return dict(total_cracks=0, total_severe=0, total_moderate=0, total_minor=0)
    with open(PERSIST_FILE, "r") as f:
        return json.load(f)


persistent_stats = load_persistent_stats()


def save_persistent_stats():
    tmp = PERSIST_FILE + ".tmp"
    with open(tmp, "w") as f:
        json.dump(persistent_stats, f)
    os.replace(tmp, PERSIST_FILE)


def update_totals(sev):
    persistent_stats["total_cracks"] += 1
    if sev == "Severe":
        persistent_stats["total_severe"] += 1
    elif sev == "Moderate":
        persistent_stats["total_moderate"] += 1
    else:
        persistent_stats["total_minor"] += 1
    save_persistent_stats()


# ==================================================
# CAPTURE THREAD (SCREEN STREAM)
# ==================================================
cap = cv2.VideoCapture(STREAM_URL)


def capture_thread():
    global latest_frame
    print("CAPTURE THREAD STARTED ✓")

    if not cap.isOpened():
        print("❌ Cannot open Screen Stream")
        return

    while True:
        ret, frame = cap.read()
        if ret:
            # Crop DJI UI
            frame = frame[CROP_TOP:CROP_BOTTOM, CROP_LEFT:CROP_RIGHT]
            with lock:
                latest_frame = frame
        else:
            time.sleep(0.05)


# ==================================================
# HELPERS
# ==================================================
def classify_severity(area):
    if area < 1500:
        return "Minor"
    elif area < 5000:
        return "Moderate"
    return "Severe"


def mask_to_bbox(mask):
    bin_mask = (mask > 0.5).astype(np.uint8)
    ys, xs = np.where(bin_mask == 1)
    if len(xs) == 0:
        return None

    x1, x2 = xs.min(), xs.max()
    y1, y2 = ys.min(), ys.max()
    w, h = max(1, x2 - x1), max(1, y2 - y1)
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
    area = int(bin_mask.sum())

    return x1, y1, w, h, cx, cy, area, bin_mask


def center_distance(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def clean_old_cracks(now):
    for cid in list(active_cracks.keys()):
        if now - active_cracks[cid]["last_seen"] > ACTIVE_TTL:
            del active_cracks[cid]


# ==================================================
# YOLO THREAD
# ==================================================
def yolo_thread():
    global latest_boxes, latest_masks, latest_count, latest_severity, next_crack_id
    print("YOLO THREAD STARTED ✓")

    while True:
        with lock:
            frame = None if latest_frame is None else latest_frame.copy()

        if frame is None:
            time.sleep(0.05)
            continue

        try:
            results = model(frame, conf=0.3)
        except:
            traceback.print_exc()
            time.sleep(YOLO_INTERVAL)
            continue

        r = results[0]
        masks = r.masks.data.cpu().numpy() if r.masks else []
        now = time.time()

        detections = []
        for mask in masks:
            out = mask_to_bbox(mask)
            if out:
                x, y, w, h, cx, cy, area, bin_mask = out
                detections.append(
                    (x, y, w, h, cx, cy, classify_severity(area), bin_mask)
                )

        with lock:
            clean_old_cracks(now)

            for x, y, w, h, cx, cy, sev, bin_mask in detections:
                best_id, best_dist = None, 1e9
                for cid, info in active_cracks.items():
                    d = center_distance((cx, cy), info["center"])
                    if d < best_dist:
                        best_dist, best_id = d, cid

                if best_dist <= CENTER_DISTANCE_THRESHOLD and best_id:
                    info = active_cracks[best_id]
                    info.update(
                        {
                            "center": (cx, cy),
                            "bbox": (x, y, w, h),
                            "mask": bin_mask,
                            "last_seen": now,
                        }
                    )
                else:
                    active_cracks[next_crack_id] = {
                        "center": (cx, cy),
                        "bbox": (x, y, w, h),
                        "mask": bin_mask,
                        "severity": sev,
                        "last_seen": now,
                    }
                    update_totals(sev)
                    next_crack_id += 1

            latest_boxes, latest_masks = [], []
            worst = "None"

            for cid, info in active_cracks.items():
                x, y, w, h = info["bbox"]
                sev = info["severity"]
                latest_boxes.append(
                    {"id": cid, "x": x, "y": y, "w": w, "h": h, "severity": sev}
                )
                latest_masks.append(info["mask"])
                if sev == "Severe":
                    worst = "Severe"
                elif sev == "Moderate" and worst != "Severe":
                    worst = "Moderate"
                elif sev == "Minor" and worst == "None":
                    worst = "Minor"

            latest_count = len(latest_boxes)
            latest_severity = worst

        time.sleep(YOLO_INTERVAL)


# ==================================================
# STREAM
# ==================================================
def stream():
    while True:
        with lock:
            frame = None if latest_frame is None else latest_frame.copy()
            boxes = list(latest_boxes)
            masks = list(latest_masks)

        if frame is None:
            continue

        for i, b in enumerate(boxes):
            x, y, w, h = b["x"], b["y"], b["w"], b["h"]
            sev = b["severity"]
            color = (
                (0, 0, 255)
                if sev == "Severe"
                else (0, 255, 255) if sev == "Moderate" else (0, 255, 0)
            )

            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            cv2.putText(frame, sev, (x, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

            if i < len(masks):
                mask = cv2.resize(masks[i], (frame.shape[1], frame.shape[0]))
                frame[mask == 1] = cv2.addWeighted(
                    frame[mask == 1], 0.7, np.full_like(frame[mask == 1], color), 0.3, 0
                )

        # FPS overlay
        cv2.putText(
            frame,
            f"FPS ~ {int(1/YOLO_INTERVAL)}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2,
        )

        _, jpeg = cv2.imencode(".jpg", frame)
        yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg.tobytes() + b"\r\n"


# ==================================================
# ROUTES
# ==================================================
@app.route("/video")
def video_feed():
    return Response(stream(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/info")
def info():
    return jsonify(
        {
            "current_count": latest_count,
            "current_severity": latest_severity,
            **persistent_stats,
        }
    )


# ==================================================
# START
# ==================================================
threading.Thread(target=capture_thread, daemon=True).start()
threading.Thread(target=yolo_thread, daemon=True).start()

if __name__ == "__main__":
    print("Server running on port 5000")
    app.run("0.0.0.0", 5000, threaded=True)
