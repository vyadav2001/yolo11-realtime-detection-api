"""
API endpoint tests.
Run: pytest tests/ -v
"""

import io
import numpy as np
import cv2
import pytest
from fastapi.testclient import TestClient

from main import app

client = TestClient(app)


def _create_test_image(width=640, height=480) -> bytes:
    """Generate a random test image as JPEG bytes."""
    img = np.random.randint(0, 255, (height, width, 3), dtype=np.uint8)
    _, buffer = cv2.imencode(".jpg", img)
    return buffer.tobytes()


def test_health_check():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert "status" in data
    assert "model_loaded" in data


def test_root():
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "running"


def test_detect_single():
    image_bytes = _create_test_image()
    response = client.post(
        "/api/v1/detect",
        files={"file": ("test.jpg", io.BytesIO(image_bytes), "image/jpeg")},
        params={"confidence": 0.5},
    )
    assert response.status_code == 200
    data = response.json()
    assert "detections" in data
    assert "inference_time_ms" in data
    assert "num_detections" in data
    assert isinstance(data["detections"], list)


def test_detect_single_with_custom_thresholds():
    image_bytes = _create_test_image()
    response = client.post(
        "/api/v1/detect",
        files={"file": ("test.png", io.BytesIO(image_bytes), "image/png")},
        params={"confidence": 0.8, "iou": 0.3},
    )
    assert response.status_code == 200


def test_detect_invalid_file():
    response = client.post(
        "/api/v1/detect",
        files={"file": ("test.txt", io.BytesIO(b"not an image"), "text/plain")},
    )
    assert response.status_code == 400


def test_detect_batch():
    images = []
    for i in range(3):
        img_bytes = _create_test_image()
        images.append(("files", (f"test_{i}.jpg", io.BytesIO(img_bytes), "image/jpeg")))

    response = client.post("/api/v1/detect/batch", files=images)
    assert response.status_code == 200
    data = response.json()
    assert data["total_images"] == 3
    assert len(data["results"]) == 3


def test_detect_batch_exceeds_limit():
    images = []
    for i in range(20):
        img_bytes = _create_test_image(100, 100)
        images.append(("files", (f"test_{i}.jpg", io.BytesIO(img_bytes), "image/jpeg")))

    response = client.post("/api/v1/detect/batch", files=images)
    assert response.status_code == 400


def test_task_not_found():
    response = client.get("/api/v1/task/nonexistent-task-id")
    # Either 404 (task not found) or 503 (Redis not available) is acceptable
    assert response.status_code in [404, 503]
