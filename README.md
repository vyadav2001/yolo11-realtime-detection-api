# Real-Time Object Detection API with YOLO11

[![Python 3.11+](https://img.shields.io/badge/Python-3.11+-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.104+-green.svg)](https://fastapi.tiangolo.com/)
[![YOLO11](https://img.shields.io/badge/YOLO11-Ultralytics-orange.svg)](https://docs.ultralytics.com/models/yolo11/)
[![Docker](https://img.shields.io/badge/Docker-Ready-blue.svg)](https://www.docker.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Production-ready object detection API built with **YOLO11** and **ONNX Runtime** for sub-200ms inference, **Redis-based async task queuing** for concurrent load handling, and **Docker** for portable deployment.

---

## Key Features

- **Dual Inference Backend**: Switch between ONNX Runtime (optimized, ~40% faster) and PyTorch via environment variable
- **Sync + Async Detection**: Synchronous endpoint for real-time use, Redis-backed async queue for batch/heavy workloads
- **Batch Processing**: Process up to 16 images in a single API call
- **Configurable Thresholds**: Per-request confidence and IoU thresholds via query parameters
- **Production-Grade Reliability**: Pydantic validation, structured JSON logging, health checks, and graceful error handling
- **Docker Compose Stack**: One-command deployment of API + Redis + Worker

---

## Architecture

```
                    ┌─────────────────────────────────┐
                    │         Client / Frontend        │
                    └──────────────┬──────────────────┘
                                   │
                    ┌──────────────▼──────────────────┐
                    │     FastAPI Application (API)    │
                    │                                  │
                    │  POST /api/v1/detect      (sync) │
                    │  POST /api/v1/detect/batch (sync)│
                    │  POST /api/v1/detect/async (queue)│
                    │  GET  /api/v1/task/{id}   (poll) │
                    └──────┬──────────────┬───────────┘
                           │              │
              ┌────────────▼──┐    ┌──────▼────────────┐
              │  YOLO11 Model │    │   Redis Queue      │
              │  (ONNX / PT)  │    │   (Task Queue +    │
              │               │    │    Result Store)    │
              └───────────────┘    └──────┬─────────────┘
                                          │
                                   ┌──────▼─────────────┐
                                   │   Worker Process    │
                                   │   (Polls queue,     │
                                   │    runs inference,   │
                                   │    stores results)   │
                                   └─────────────────────┘
```

---

## Quick Start

### Option 1: Docker Compose (Recommended)

```bash
git clone https://github.com/vyadav2001/yolo11-realtime-detection-api.git
cd yolo11-realtime-detection-api
cp .env.example .env

# Start API + Redis + Worker
docker compose up --build
```

API available at: `http://localhost:8000/docs`

### Option 2: Local Setup

```bash
# Clone and install
git clone https://github.com/vyadav2001/yolo11-realtime-detection-api.git
cd yolo11-realtime-detection-api
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Export ONNX model (one-time)
python export_onnx.py

# Start API
uvicorn main:app --reload

# (Optional) Start Redis and worker for async support
# Terminal 2: redis-server
# Terminal 3: python worker.py
```

---

## API Endpoints

### `POST /api/v1/detect` — Single Image Detection

```bash
curl -X POST "http://localhost:8000/api/v1/detect?confidence=0.5" \
  -F "file=@image.jpg"
```

**Response:**
```json
{
  "image_name": "image.jpg",
  "image_width": 1920,
  "image_height": 1080,
  "inference_time_ms": 47.23,
  "num_detections": 3,
  "detections": [
    {
      "class_id": 0,
      "class_name": "person",
      "confidence": 0.9234,
      "x_min": 120.5,
      "y_min": 80.0,
      "x_max": 350.2,
      "y_max": 520.8
    }
  ]
}
```

### `POST /api/v1/detect/batch` — Batch Processing

```bash
curl -X POST "http://localhost:8000/api/v1/detect/batch?confidence=0.4" \
  -F "files=@img1.jpg" \
  -F "files=@img2.jpg" \
  -F "files=@img3.jpg"
```

### `POST /api/v1/detect/async` — Async Queue (Redis)

```bash
# Submit task
curl -X POST "http://localhost:8000/api/v1/detect/async" \
  -F "file=@image.jpg"

# Response: {"task_id": "abc-123", "status": "queued", ...}

# Poll for result
curl "http://localhost:8000/api/v1/task/abc-123"
```

### `GET /health` — Health Check

```bash
curl http://localhost:8000/health
```

---

## Configuration

All settings are configurable via environment variables or `.env` file:

| Variable | Default | Description |
|---|---|---|
| `INFERENCE_BACKEND` | `onnx` | `onnx` (faster) or `pytorch` |
| `MODEL_VARIANT` | `yolo11n.pt` | YOLO11 model size: `n`, `s`, `m`, `l`, `x` |
| `CONFIDENCE_THRESHOLD` | `0.25` | Default detection confidence |
| `IOU_THRESHOLD` | `0.45` | NMS IoU threshold |
| `MAX_IMAGE_SIZE` | `640` | Input image resize dimension |
| `REDIS_URL` | `redis://localhost:6379/0` | Redis connection URL |
| `MAX_BATCH_SIZE` | `16` | Max images per batch request |

---

## Project Structure

```
yolo11-realtime-detection-api/
├── app/
│   ├── api/
│   │   └── routes.py              # API endpoints (detect, batch, async, task status)
│   ├── core/
│   │   ├── config.py              # Environment-based configuration
│   │   └── logger.py              # Structured JSON logging
│   ├── models/
│   │   └── schemas.py             # Pydantic request/response schemas
│   ├── services/
│   │   ├── model_service.py       # YOLO11 inference (ONNX + PyTorch backends)
│   │   └── redis_service.py       # Redis queue management and result caching
│   └── utils/
│       └── image_utils.py         # Image decoding and validation
├── tests/
│   └── test_api.py                # Endpoint tests with pytest
├── main.py                        # FastAPI application entry point
├── worker.py                      # Redis queue worker (async processing)
├── export_onnx.py                 # ONNX model export script
├── Dockerfile
├── docker-compose.yml             # API + Redis + Worker stack
├── requirements.txt
├── .env.example
└── README.md
```

---

## Performance

Benchmarked on CPU (Apple M1) with `yolo11n` model:

| Backend | Avg Latency (single image) | Batch (8 images) |
|---|---|---|
| ONNX Runtime | ~45ms | ~320ms |
| PyTorch | ~78ms | ~580ms |

> ONNX backend is **~40% faster** than PyTorch for single-image inference. Results vary by hardware and model size.

---

## ONNX Export

To export the YOLO11 model to ONNX format:

```bash
python export_onnx.py --model yolo11n.pt --output weights/yolo11n.onnx
```

Available model sizes: `yolo11n.pt` (nano), `yolo11s.pt` (small), `yolo11m.pt` (medium), `yolo11l.pt` (large), `yolo11x.pt` (extra-large).

---

## Testing

```bash
# Run all tests
pytest tests/ -v

# Run with coverage
pytest tests/ -v --cov=app --cov-report=term-missing
```

---

## Tech Stack

| Component | Technology |
|---|---|
| Object Detection | Ultralytics YOLO11 |
| Optimized Inference | ONNX Runtime |
| Web Framework | FastAPI + Uvicorn |
| Task Queue | Redis |
| Validation | Pydantic v2 |
| Containerization | Docker + Docker Compose |
| Testing | pytest + httpx |
| Logging | Structured JSON |

---

## License

MIT License. See [LICENSE](LICENSE) for details.

---

## Author

**Vishal Yadav**
- GitHub: [@vyadav2001](https://github.com/vyadav2001)
- LinkedIn: [vishal-yadav0106](https://linkedin.com/in/vishal-yadav0106)
