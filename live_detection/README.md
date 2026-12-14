# WallSpect Live Crack Detection

This folder contains WallSpect's standalone live camera crack detection, segmentation, and session-tracking application. It connects to an IP Webcam stream (or any OpenCV-compatible video source), runs YOLOv8 segmentation with ByteTrack tracking in real time, and serves a React dashboard over FastAPI.

## What it can do

- **Live MJPEG stream annotation**: Captures frames from an IP Webcam feed and streams annotated frames (`/stream`) with segmentation masks, bounding boxes, crack tracker IDs, and confidence scores, automatically reconnecting if the stream drops.
- **Live detection settings**: Adjust the confidence threshold (`1%`–`99%`) and toggle bounding boxes, segmentation masks, confidence values, and crack IDs from the Settings modal without restarting the server.
- **Real-time counters**: Shows the number of cracks in the current frame, cumulative distinct tracked cracks for the active session, and live session duration.
- **Session management & persistence**: Start, save and stop, or reset counting sessions. Saved sessions persist across server restarts in `backend/session_history.json`.
- **Scrollable history & CSV export**: Displays saved sessions in a 5-row scrollable table with sticky headers and exports the history to `wallspect-session-history.csv`.

## Model

The backend loads the `best.pt` checkpoint placed at the project root by default:

```text
crack_yolov8s_gpu_best.pt
```

The path is set by `MODEL_PATH` in `backend/server.py`. To use a different checkpoint (such as `runs/segment/crack_yolov8s_gpu/weights/best.pt` or the CPU checkpoint `runs/segment/crack_yolov8n_cpu/weights/best.pt`), update `MODEL_PATH`. The checkpoint must exist on the machine running the backend.

## Folder structure

```text
live_detection/
├── backend/
│   ├── server.py                  # FastAPI API, MJPEG stream, and YOLO/ByteTrack workers
│   └── session_history.json       # Created/updated when sessions are saved
├── frontend/
│   ├── src/
│   │   ├── api/
│   │   │   └── captureApi.js      # Fetch helpers for status, history, settings, and sessions
│   │   ├── components/            # Header, stream panel, controls, history table, settings modal, footer
│   │   ├── hooks/
│   │   │   └── useCaptureDashboard.js
│   │   ├── utils/
│   │   │   ├── exportHistory.js   # CSV export utility
│   │   │   └── formatters.js      # Timestamp and duration formatters
│   │   ├── App.jsx                # Dashboard composition
│   │   ├── main.jsx               # React entry point
│   │   └── style.css              # Dashboard styling
│   ├── index.html
│   ├── package.json
│   └── vite.config.js
├── README.md
└── requirements.txt
```

## Requirements

From the project root, activate your Python virtual environment and install the live detection Python dependencies:

```bash
pip install -r live_detection/requirements.txt
```

The frontend requires Node.js and npm. Install its packages and build the React bundle:

```bash
cd live_detection/frontend
npm install
npm run build
cd ../..
```

## How to use it

### 1. Run with IP Webcam

1. Connect your phone and laptop to the same Wi-Fi network.
2. Start the IP Webcam server on your phone and note its video URL (typically `http://PHONE_IP:8080/video`).
3. From the project root, start the live detection server:

```bash
python live_detection/backend/server.py --source http://PHONE_IP:8080/video
```

4. Open [http://localhost:8000](http://localhost:8000) in your browser. If port `8000` is already in use (for example by `static_detection`), pass `--port 8001` and open [http://localhost:8001](http://localhost:8001).

#### CLI options

- `--source` (required): Video stream URL or source passed to OpenCV `VideoCapture`.
- `--imgsz` (default `512`): Inference image size (use e.g. `384` for faster inference or `640` for finer detail).
- `--width` (default `640`): Maximum frame width resized before inference.
- `--port` (default `8000`): Port for the FastAPI/Uvicorn server.

### 2. Frontend development mode (optional)

To run Vite with hot reload alongside FastAPI, set `LIVE_DETECTION_SOURCE` and start Uvicorn from the project root in one terminal:

```bash
LIVE_DETECTION_SOURCE=http://PHONE_IP:8080/video uvicorn live_detection.backend.server:app --reload --port 8000
```

In a second terminal, start Vite:

```bash
cd live_detection/frontend
npm run dev
```

Vite proxies `/status`, `/history`, `/settings`, `/stream`, `/start-session`, `/reset-session`, `/save-session`, and `/health` to port `8000` (override the proxy target with `VITE_BACKEND_URL` if needed).

### 3. Dashboard controls

- **Settings (gear button)**: Adjust the minimum confidence threshold and toggle bounding boxes, segmentation masks, confidence values, and crack IDs. Detections below the confidence threshold are hidden and not counted.
- **Cracks in current frame**: Number of cracks detected in the latest processed frame.
- **Start session**: Begins cumulative counting of distinct ByteTrack crack IDs and starts the session timer. Live detections remain visible before a session starts.
- **Save and stop session**: Saves the session ID, start time, end time, duration (in minutes), and total crack count to `backend/session_history.json`, then resets the active counters.
- **Reset session**: Stops the active session and clears its cumulative count without saving a history entry.
- **Export**: Downloads the saved session history table as `wallspect-session-history.csv`.

## Notes

- **Cumulative crack count**: Counts distinct tracker IDs observed while a session is active. If tracking loses and reacquires a crack, it may receive a new ID and be counted again.
- **Persistence**: Saved history in `backend/session_history.json` persists across server restarts, while an active unsaved session is kept in memory only.
