"""
Application configuration loaded from environment variables.
"""

import os
from dataclasses import dataclass


@dataclass
class Settings:
    # App
    APP_NAME: str = "YOLO11 Real-Time Detection API"
    APP_VERSION: str = "1.0.0"
    DEBUG: bool = os.getenv("DEBUG", "false").lower() == "true"
    HOST: str = os.getenv("HOST", "0.0.0.0")
    PORT: int = int(os.getenv("PORT", "8000"))
    WORKERS: int = int(os.getenv("WORKERS", "1"))

    # Model
    MODEL_VARIANT: str = os.getenv("MODEL_VARIANT", "yolo11n.pt")
    INFERENCE_BACKEND: str = os.getenv("INFERENCE_BACKEND", "onnx")  # "onnx" or "pytorch"
    ONNX_MODEL_PATH: str = os.getenv("ONNX_MODEL_PATH", "weights/yolo11n.onnx")
    CONFIDENCE_THRESHOLD: float = float(os.getenv("CONFIDENCE_THRESHOLD", "0.25"))
    IOU_THRESHOLD: float = float(os.getenv("IOU_THRESHOLD", "0.45"))
    MAX_IMAGE_SIZE: int = int(os.getenv("MAX_IMAGE_SIZE", "640"))

    # Redis
    REDIS_URL: str = os.getenv("REDIS_URL", "redis://localhost:6379/0")
    QUEUE_NAME: str = os.getenv("QUEUE_NAME", "detection_queue")
    RESULT_TTL: int = int(os.getenv("RESULT_TTL", "300"))  # seconds

    # Limits
    MAX_BATCH_SIZE: int = int(os.getenv("MAX_BATCH_SIZE", "16"))
    MAX_FILE_SIZE_MB: int = int(os.getenv("MAX_FILE_SIZE_MB", "10"))


settings = Settings()
