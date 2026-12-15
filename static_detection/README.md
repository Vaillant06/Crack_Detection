# WallSpeact Static Crack Detection

This folder contains WallSpect's standalone image and video upload application. It uses the trained YOLO segmentation model to detect cracks, draw masks and boxes, and show annotated results in a browser. It does not use the live camera feed.

## Model

The backend loads this checkpoint by default:

```text
crack_yolov8s_gpu_best.pt
```

This checkpoint lives in the project root, outside the `static_detection/` folder. The path is set by `MODEL_PATH` in `backend/app.py`. To use a different trained checkpoint, update that constant. The model file must be present on the machine running the backend; it is not copied into the frontend or uploaded by the browser.

## Folder structure

```text
static_detection/
├── .dockerignore              # Excludes local caches, node_modules, dist, and results
├── Dockerfile                 # Multi-stage React + FastAPI image build
├── docker-compose.yml         # Single-command container setup
├── backend/
│   ├── __init__.py
│   └── app.py                 # FastAPI API and model inference
├── requirements.txt           # Python dependencies for this app
├── frontend/
│   ├── src/
│   │   ├── App.jsx            # Connects the page components and state
│   │   ├── main.jsx           # React entry point
│   │   ├── components/        # Header, upload, settings, and preview UI
│   │   ├── hooks/             # Media selection and model status
│   │   ├── services/          # API requests
│   │   └── style.css          # Shared app styling
│   ├── index.html
│   ├── package.json
│   └── vite.config.js
└── results/                   # Generated annotated images and videos
```

`results/` is created automatically if it does not exist. Old results are removed when another file is processed if they are more than 24 hours old.

## Deploy with Docker (`static_detection/` only)

All Docker configuration lives inside `static_detection/`, so you can deploy from this folder alone. By default, the `Dockerfile` builds the React frontend, installs CPU PyTorch + FastAPI dependencies, and downloads `crack_yolov8s_gpu_best.pt` from GitHub LFS (`MODEL_URL`).

Build and run with Docker Compose from inside `static_detection/`:

```bash
cd static_detection
docker compose up -d --build
```

Or build and run with `docker` directly:

```bash
cd static_detection
docker build -t wallspect-static .
docker run -d -p 8000:8000 --name wallspect-static wallspect-static
```

Open [http://localhost:8000](http://localhost:8000).

- To bind-mount a local checkpoint instead of downloading during build, pass `--build-arg MODEL_URL=""` and mount your `.pt` file at runtime with `-v /path/to/crack_yolov8s_gpu_best.pt:/app/crack_yolov8s_gpu_best.pt:ro` (or set `-e MODEL_PATH=/path/inside/container.pt`).
- To install CUDA PyTorch wheels instead of CPU wheels, pass `--build-arg TORCH_INDEX_URL=https://pypi.org/simple`.

## Requirements

From the project root, create and activate a virtual environment, then install this app's Python dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r static_detection/requirements.txt
```

On Windows, activate with `.venv\Scripts\activate` before installing the requirements.

The frontend needs Node.js and npm. Install its packages and build the React app:

```bash
cd static_detection/frontend
npm install
npm run build
cd ../..
```

## Start the application

From the project root, start the API and web app:

```bash
uvicorn static_detection.backend.app:app --host 0.0.0.0 --port 8000
```

Open [http://localhost:8000](http://localhost:8000). The same server serves the built React frontend and the FastAPI endpoints.

For frontend development, run the API with reload in one terminal:

```bash
uvicorn static_detection.backend.app:app --reload --port 8000
```

In another terminal, start Vite:

```bash
cd static_detection/frontend
npm run dev
```

Vite displays the development page and proxies API requests to port 8000.

## Use the app

1. Open the app in a browser.
2. Select or drop an image (`JPG`, `PNG`, or `WEBP`) or a video (`MP4`, `MOV`, `AVI`, `MKV`, or `WEBM`).
3. Adjust the confidence threshold and choose whether to show boxes, masks, confidence values, and crack IDs.
4. Select **Analyze image** or **Analyze video**.
5. Review the annotated output and crack count, then select **Download result** to save it.

Images use numbered labels for detected cracks. Videos use tracker IDs and show the number of distinct tracked cracks across the clip. Annotated video is encoded as H.264 MP4 for browser playback.

## Upload and output limits

- Maximum upload size: 100 MB.
- Maximum video length: 3 minutes or 5,400 frames.
- Source uploads are deleted after processing.
- Annotated results are stored under `results/` and cleaned up after 24 hours when another file is processed.
- The model runs on the backend machine. Inference requests share one model and are processed one at a time; concurrent uploads wait their turn.

The output transcoder uses `imageio-ffmpeg` from `static_detection/requirements.txt`. If it is not installed, the backend can use a system `ffmpeg` executable on `PATH` instead.
