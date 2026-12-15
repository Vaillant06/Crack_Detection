# WallSpect — Wall Crack Detection and Segmentation

WallSpect uses a YOLOv8 segmentation model to detect cracks, draw masks and boxes, and count cracks in images, videos, or a live camera feed. The upload application and live camera application are separate deployments.

**Try the hosted upload app:** [https://wallspect.onrender.com/](https://wallspect.onrender.com/) *(runs `static_detection/` on Render; if the free instance has spun down after inactivity, the first request may take ~1 minute to wake up).*

## How to use it

1. Try the deployed image and video upload app directly at [https://wallspect.onrender.com/](https://wallspect.onrender.com/), or run either app locally using the setup below.
2. Train or provide a checkpoint. Both `static_detection/` and `live_detection/` load `crack_yolov8s_gpu_best.pt` from the project root by default. To change a model, update that app's `MODEL_PATH` constant.
3. Use `static_detection/` to upload and analyze image or video files. Use `live_detection/` to run the IP Webcam live camera dashboard.

See the setup, training, sample testing, static detection, and live detection sections below for commands.

## Project layout

```text
Crack_Detection/
├── crack_yolov8s_gpu_best.pt        # shared checkpoint used by static_detection, live_detection, and model_train_test
├── static_detection/                # React + FastAPI image/video upload app
│   ├── .dockerignore
│   ├── Dockerfile
│   ├── docker-compose.yml
│   ├── README.md
│   ├── backend/
│   │   └── app.py
│   ├── requirements.txt
│   ├── frontend/
│   │   ├── src/
│   │   │   ├── App.jsx
│   │   │   ├── main.jsx
│   │   │   ├── components/
│   │   │   ├── hooks/
│   │   │   ├── services/
│   │   │   └── style.css
│   │   ├── package.json
│   │   └── vite.config.js
│   └── results/                     # temporary annotated results
├── live_detection/                  # live camera capture and session dashboard
│   ├── README.md
│   ├── backend/
│   │   ├── server.py
│   │   └── session_history.json     # created when the first session is saved
│   ├── requirements.txt
│   └── frontend/
│       ├── index.html
│       ├── package.json
│       └── src/                     # React dashboard, components, hooks, and utils
├── model_train_test/
│   ├── dataset/
│   │   ├── train/
│   │   │   ├── images/
│   │   │   └── labels/
│   │   ├── valid/
│   │   │   ├── images/
│   │   │   └── labels/
│   │   ├── test/
│   │   │   ├── images/
│   │   │   └── labels/
│   │   └── data.yaml
│   ├── runs/segment/
│   │   ├── crack_yolov8n_cpu/weights/best.pt
│   │   └── crack_yolov8s_gpu/weights/best.pt
│   ├── yolo_models/
│   │   ├── yolov8n-seg.pt
│   │   └── yolov8s-seg.pt
│   ├── train_model.py
│   ├── realtime_test.py
│   ├── test_model.py
│   └── sample_test_images/
├── requirements.txt
└── README.md
```

## Environment setup

Create and activate a virtual environment, then install the full project's dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows, activate with `.venv\Scripts\activate`.

Each application also has its own `requirements.txt`. See [static_detection/README.md](static_detection/README.md) or [live_detection/README.md](live_detection/README.md) for app-specific setup.

## Dataset

The YOLO segmentation dataset is configured in `model_train_test/dataset/data.yaml`. It expects `train`, `valid`, and `test` folders, each with `images/` and `labels/` subfolders.

## Train the model

`model_train_test/train_model.py` keeps CPU and GPU model/parameter profiles together near the top of the file. It defaults to the CPU profile (`yolov8n-seg`, 512px images, batch 4). To train on GPU, change `ACTIVE_PROFILE` from `"cpu"` to `"gpu"`. That profile uses `yolov8s-seg`, 640px images, automatic batch sizing, GPU device 0, eight data workers, and mixed precision. It reads the dataset and pretrained weights from `model_train_test/` and saves training runs under `model_train_test/runs/segment/`.

Start training with:

```bash
python model_train_test/train_model.py
```

Training results are saved under `model_train_test/runs/segment/crack_yolov8n_cpu/`.

## Test sample images

`model_train_test/test_model.py` runs `crack_yolov8s_gpu_best.pt` on the images in `model_train_test/sample_test_images/` and saves annotated predictions under `model_train_test/runs/segment/predict/` (or the next numbered prediction folder):

```bash
python model_train_test/test_model.py
```

For live laptop webcam testing, run `python model_train_test/realtime_test.py`. The scripts resolve the checkpoint from the project root and dataset, sample image, and output paths from `model_train_test/`, so they can be launched from any working directory.

## Static crack detection (`static_detection/`)

**Live app:** [https://wallspect.onrender.com/](https://wallspect.onrender.com/)

The static detection app in `static_detection/` uses React with Vite and a FastAPI backend to analyze uploaded images and videos without a live camera feed. It loads `crack_yolov8s_gpu_best.pt` from the project root and lets you:

- **Upload images or videos**: Drag and drop or browse `JPG`, `PNG`, and `WEBP` images or `MP4`, `MOV`, `AVI`, `MKV`, and `WEBM` videos (up to 100 MB; videos up to 3 minutes or 5,400 frames).
- **Check model readiness**: Shows whether the backend checkpoint is available via `/api/health`.
- **Customize detection overlays**: Adjust the confidence threshold (`1%`–`99%`) and toggle bounding boxes, segmentation masks, confidence values, and crack IDs (per-image `#N` labels for images; ByteTrack IDs across frames for videos).
- **Preview and download results**: Displays the annotated image or browser-playable H.264 MP4 video (transcoded via `imageio-ffmpeg` or system `ffmpeg`), crack count (plus frame count for videos), and a **Download result** button.
- **Automatic cleanup**: Deletes temporary source uploads immediately after processing and removes annotated outputs from `static_detection/results/` after 24 hours when a new file is processed.

Build the frontend once, then start the API and app from the project root:

```bash
pip install -r static_detection/requirements.txt
cd static_detection/frontend
npm install
npm run build
cd ../..
uvicorn static_detection.backend.app:app --host 0.0.0.0 --port 8000
```

Open `http://localhost:8000`. During frontend development, run `uvicorn static_detection.backend.app:app --reload` in one terminal and `npm run dev` from `static_detection/frontend` in another; Vite serves the React app and proxies `/api` and `/results` requests to port 8000.

Or deploy `static_detection/` as a standalone Docker container from inside `static_detection/`:

```bash
cd static_detection
docker compose up -d --build
```

See [static_detection/README.md](static_detection/README.md) for the upload app's complete folder structure, Docker build options (`MODEL_URL`, `MODEL_PATH`, `TORCH_INDEX_URL`), and usage details.

## Live camera detection with IP Webcam

1. Connect the phone and laptop to the same Wi-Fi network.
2. Start the IP Webcam server on the phone and note its video URL. It commonly looks like `http://PHONE_IP:8080/video`.
3. Build the React frontend once, then start the live detection server from the project root:

   ```bash
   pip install -r live_detection/requirements.txt
   cd live_detection/frontend
   npm install
   npm run build
   cd ../..
   python live_detection/backend/server.py --source http://PHONE_IP:8080/video
   ```
4. Open `http://localhost:8000` in a browser on the laptop. If the upload app is also running on port 8000, add `--port 8001` to the live camera command and open `http://localhost:8001`.

The server in `live_detection/` loads `crack_yolov8s_gpu_best.pt` from the project root, annotates the camera feed with segmentation masks and boxes, and updates the dashboard counters. Use the gear button in the upper-right corner to adjust the confidence threshold and choose whether to show boxes, masks, confidence values, and crack IDs. Use `--imgsz 384` for faster inference or a larger value for more image detail; the default is 512. `--width` controls the maximum frame width sent to inference and defaults to 640.

See [live_detection/README.md](live_detection/README.md) for the complete folder structure, frontend build, and development commands.

### Dashboard counters and session history

- **Cracks in current frame** shows detections in the latest processed frame.
- Click **Start session** to begin cumulative counting and record the start time. Live detections remain visible before a session starts.
- **Cumulative cracks this session** counts distinct tracker IDs observed after the start click. It is an estimate; if tracking loses and reacquires a crack, it can be counted again.
- **Save and stop session** records the session ID, start time, stop time, duration in minutes, and total crack count in `live_detection/backend/session_history.json`, then stops counting.
- **Reset session** stops the active session, clears its cumulative count, and stops the timer without saving a history entry. Start a new session to resume counting.
- **Export** downloads the saved session history as `wallspect-session-history.csv`.

Saved history persists across server restarts. An active session and its unsaved count are held in memory and reset when the server restarts.

## Dependencies

The project uses Ultralytics YOLO, OpenCV, NumPy, PyYAML, FastAPI, Uvicorn, and imageio-ffmpeg. Both the `static_detection/` and `live_detection/` frontends use React and Vite, served by FastAPI/Uvicorn backends.

## About Me

I'm Sreenath, the creator of WallSpect. I built this project to apply computer vision to real-time wall crack detection and segmentation using YOLOv8 and OpenCV.

## Copyright and third-party licenses

Copyright © 2026 Sreenath for the original WallSpect code and interface. This repository does not currently include a project-wide license for that original work, so the third-party licenses below should not be taken as permission to reuse or redistribute the entire project.

The dataset is from the [Roboflow Road Crack dataset, version 2](https://universe.roboflow.com/crackdetection-w7ro4/road-crack-b7kdg-0l2wu/dataset/2), identified in `model_train_test/dataset/data.yaml` as licensed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/). Reusers should credit the dataset source and link to the license.

The project uses Ultralytics YOLOv8 and its pretrained weights. Ultralytics lists [AGPL-3.0 and Enterprise licensing options](https://www.ultralytics.com/license); review the applicable terms before redistributing or deploying this project. OpenCV and the other dependencies retain their own licenses.
