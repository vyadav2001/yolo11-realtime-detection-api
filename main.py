"""
Real-Time Object Detection API with YOLO11
FastAPI application entry point
"""

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.core.config import settings
from app.core.logger import setup_logger
from app.api.routes import router as detection_router
from app.services.model_service import ModelService

logger = setup_logger(__name__)

app = FastAPI(
    title=settings.APP_NAME,
    description="Production-ready object detection API using YOLO11 with ONNX-optimized inference, Redis-based request queuing, and Docker containerization.",
    version=settings.APP_VERSION,
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(detection_router, prefix="/api/v1", tags=["Detection"])


@app.on_event("startup")
async def startup_event():
    """Load model on startup to avoid cold-start latency."""
    logger.info("Loading YOLO11 model...")
    ModelService.load_model()
    logger.info(f"Model loaded successfully. Backend: {settings.INFERENCE_BACKEND}")


@app.get("/", tags=["Health"])
async def root():
    return {
        "service": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "status": "running",
        "inference_backend": settings.INFERENCE_BACKEND,
    }


@app.get("/health", tags=["Health"])
async def health_check():
    model_loaded = ModelService.is_loaded()
    return {
        "status": "healthy" if model_loaded else "degraded",
        "model_loaded": model_loaded,
        "model_variant": settings.MODEL_VARIANT,
        "inference_backend": settings.INFERENCE_BACKEND,
    }


if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=settings.DEBUG,
        workers=settings.WORKERS,
    )
