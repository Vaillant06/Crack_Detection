# WallSpect — Live Wall Crack Detection and Segmentation

WallSpect uses a YOLOv8 segmentation model to detect cracks, draw masks and boxes, and count tracked cracks in a live camera feed. The live camera source is an Android phone running IP Webcam. The laptop runs inference and serves the dashboard.

## How to use it

1. Install the dependencies and use the dataset in the YOLO segmentation layout described below.
2. Train or provide a trained checkpoint. The GPU live server expects `runs/segment/crack_yolov8s_gpu/weights/best.pt`; if you train with the CPU profile instead, change `MODEL_PATH` in `live_detection/backend/server.py` to the resulting `runs/segment/crack_yolov8n_cpu/weights/best.pt`.
3. For live inspection, start IP Webcam on an Android phone, run the server with its video URL, and open the dashboard on the laptop. Use the dashboard to view masks and boxes, watch current and cumulative tracked counts, then save or reset a session.

See the setup, training, sample testing, and live detection sections below for commands.

## Project layout

```text
Crack_Detection/
├── dataset/
│   ├── train/
│   │   ├── images/
│   │   └── labels/
│   ├── valid/
│   │   ├── images/
│   │   └── labels/
│   ├── test/
│   │   ├── images/
│   │   └── labels/
│   └── data.yaml
├── live_detection/
│   ├── backend/
│   │   ├── server.py
│   │   └── session_history.json  # created when the first session is saved
│   └── frontend/
│       ├── index.html
│       ├── script.js
│       └── style.css
├── runs/
│   └── segment/
│       ├── crack_yolov8n_cpu/weights/best.pt
│       └── crack_yolov8s_gpu/weights/best.pt
├── sample_test_images/
├── yolo_models/
│   ├── yolov8n-seg.pt
│   └── yolov8s-seg.pt
├── realtime_test.py
├── test_model.py
├── train_model.py
├── requirements.txt
└── README.md
```

## Environment setup

Create and activate a virtual environment, then install the project dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows, activate with `.venv\Scripts\activate`.

## Dataset

The YOLO segmentation dataset is configured in `dataset/data.yaml`. It expects images and labels in `train`, `valid`, and `test` subfolders under `dataset/`.

## Train the model

`train_model.py` keeps CPU and GPU model/parameter profiles together near the top of the file. It defaults to the CPU profile (`yolov8n-seg`, 512px images, batch 4). To train on GPU, change `ACTIVE_PROFILE` from `"cpu"` to `"gpu"`. That profile uses `yolov8s-seg`, 640px images, automatic batch sizing, GPU device 0, eight data workers, and mixed precision.

Start training with:

```bash
python train_model.py
```

Training results are saved under `runs/segment/crack_yolov8n_cpu/`.

## Test sample images

`test_model.py` runs the trained small segmentation model on the images in `sample_test_images/` and saves annotated predictions under `runs/segment/predict/` (or the next numbered prediction folder):

```bash
python test_model.py
```

## Live detection with IP Webcam

1. Connect the phone and laptop to the same Wi-Fi network.
2. Start the IP Webcam server on the phone and note its video URL. It commonly looks like `http://PHONE_IP:8080/video`.
3. From the project root, start the live detection server:

   ```bash
   python live_detection/backend/server.py --source http://PHONE_IP:8080/video
   ```
4. Open `http://localhost:8000` in a browser on the laptop.

The server loads `runs/segment/crack_yolov8s_gpu/weights/best.pt`, annotates the camera feed with segmentation masks and boxes, and updates the dashboard counters. Use the gear button in the upper-right corner to adjust the confidence threshold and choose whether to show boxes, masks, confidence values, and crack IDs. Use `--imgsz 384` for faster inference or a larger value for more image detail; the default is 512. `--width` controls the maximum frame width sent to inference and defaults to 640.

### Dashboard counters and session history

- **Cracks in current frame** shows detections in the latest processed frame.
- Click **Start session** to begin cumulative counting and record the start time. Live detections remain visible before a session starts.
- **Cumulative cracks this session** counts distinct tracker IDs observed after the start click. It is an estimate; if tracking loses and reacquires a crack, it can be counted again.
- **Save and stop session** records the session ID, start time, stop time, duration in minutes, and total crack count in `live_detection/backend/session_history.json`, then stops counting.
- **Reset session** stops the active session, clears its cumulative count, and stops the timer without saving a history entry. Start a new session to resume counting.

Saved history persists across server restarts. An active session and its unsaved count are held in memory and reset when the server restarts.

## Dependencies

The project uses Ultralytics YOLO, OpenCV, NumPy, and PyYAML. Live detection uses Python's standard HTTP server and does not require a separate web framework.

## About Me

I'm Sreenath, the creator of WallSpect. I built this project to apply computer vision to real-time wall crack detection and segmentation using YOLOv8 and OpenCV.

## Copyright and third-party licenses

Copyright © 2026 Sreenath for the original WallSpect code and interface. This repository does not currently include a project-wide license for that original work, so the third-party licenses below should not be taken as permission to reuse or redistribute the entire project.

The dataset is from the [Roboflow Road Crack dataset, version 2](https://universe.roboflow.com/crackdetection-w7ro4/road-crack-b7kdg-0l2wu/dataset/2), identified in `dataset/data.yaml` as licensed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/). Reusers should credit the dataset source and link to the license.

The project uses Ultralytics YOLOv8 and its pretrained weights. Ultralytics lists [AGPL-3.0 and Enterprise licensing options](https://www.ultralytics.com/license); review the applicable terms before redistributing or deploying this project. OpenCV and the other dependencies retain their own licenses.
