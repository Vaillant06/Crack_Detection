# Stage 1: Build the React + Vite frontend
FROM node:22-alpine AS frontend-builder

WORKDIR /app/static_detection/frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

# Stage 2: FastAPI + YOLOv8 runtime
FROM python:3.11-slim

ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu
ARG MODEL_URL=https://github.com/Vaillant06/Crack_Detection/raw/main/crack_yolov8s_gpu_best.pt

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    YOLO_CONFIG_DIR=/tmp/Ultralytics \
    PORT=8000

WORKDIR /app

# Install PyTorch (CPU wheels by default; pass --build-arg TORCH_INDEX_URL=https://pypi.org/simple for CUDA)
RUN pip install --index-url "${TORCH_INDEX_URL}" torch torchvision

COPY requirements.txt ./static_detection/requirements.txt
RUN pip install -r ./static_detection/requirements.txt && \
    pip uninstall -y opencv-python && \
    pip install opencv-python-headless

COPY backend ./static_detection/backend
COPY --from=frontend-builder /app/static_detection/frontend/dist ./static_detection/frontend/dist

# Fetch the GitHub-hosted checkpoint into /app/crack_yolov8s_gpu_best.pt unless MODEL_URL is empty
RUN if [ -n "${MODEL_URL}" ]; then \
        python -c "import sys, urllib.request; urllib.request.urlretrieve(sys.argv[1], '/app/crack_yolov8s_gpu_best.pt')" "${MODEL_URL}" && \
        test "$(wc -c < /app/crack_yolov8s_gpu_best.pt)" -gt 1000000; \
    fi

RUN mkdir -p /app/static_detection/results

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\", 8000)}/api/health', timeout=3)" || exit 1

CMD ["sh", "-c", "uvicorn static_detection.backend.app:app --host 0.0.0.0 --port ${PORT:-8000}"]
