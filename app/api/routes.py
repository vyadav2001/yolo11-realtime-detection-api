"""
API routes for object detection endpoints.
"""

import time
from typing import List, Optional

from fastapi import APIRouter, File, UploadFile, Query, HTTPException

from app.core.config import settings
from app.core.logger import setup_logger
from app.models.schemas import (
    DetectionResult,
    BatchDetectionResult,
    AsyncTaskResponse,
    TaskStatusResponse,
    ErrorResponse,
)
from app.services.model_service import ModelService
from app.services.redis_service import RedisService
from app.utils.image_utils import read_image, validate_image_file

logger = setup_logger(__name__)
router = APIRouter()


@router.post(
    "/detect",
    response_model=DetectionResult,
    responses={400: {"model": ErrorResponse}, 500: {"model": ErrorResponse}},
    summary="Detect objects in a single image",
    description="Upload an image and receive bounding box detections with class labels, confidence scores, and inference time.",
)
async def detect_single(
    file: UploadFile = File(..., description="Image file (jpg, png, bmp, webp)"),
    confidence: float = Query(
        default=settings.CONFIDENCE_THRESHOLD,
        ge=0.01, le=1.0,
        description="Minimum confidence threshold for detections",
    ),
    iou: float = Query(
        default=settings.IOU_THRESHOLD,
        ge=0.01, le=1.0,
        description="IoU threshold for Non-Maximum Suppression",
    ),
):
    if not validate_image_file(file.filename):
        raise HTTPException(status_code=400, detail="Unsupported image format. Use jpg, png, bmp, or webp.")

    try:
        image = await read_image(file)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    result = ModelService.predict(image, image_name=file.filename, confidence=confidence, iou=iou)
    logger.info(f"Detected {result.num_detections} objects in {file.filename} ({result.inference_time_ms}ms)")
    return result


@router.post(
    "/detect/batch",
    response_model=BatchDetectionResult,
    responses={400: {"model": ErrorResponse}},
    summary="Detect objects in multiple images",
    description=f"Upload up to {settings.MAX_BATCH_SIZE} images for batch processing. Returns detections for each image.",
)
async def detect_batch(
    files: List[UploadFile] = File(..., description="Multiple image files"),
    confidence: float = Query(default=settings.CONFIDENCE_THRESHOLD, ge=0.01, le=1.0),
    iou: float = Query(default=settings.IOU_THRESHOLD, ge=0.01, le=1.0),
):
    if len(files) > settings.MAX_BATCH_SIZE:
        raise HTTPException(
            status_code=400,
            detail=f"Maximum {settings.MAX_BATCH_SIZE} images per batch. Received {len(files)}.",
        )

    results = []
    total_start = time.perf_counter()

    for file in files:
        if not validate_image_file(file.filename):
            logger.warning(f"Skipping unsupported file: {file.filename}")
            continue

        try:
            image = await read_image(file)
            result = ModelService.predict(image, image_name=file.filename, confidence=confidence, iou=iou)
            results.append(result)
        except Exception as e:
            logger.error(f"Error processing {file.filename}: {e}")
            continue

    total_ms = (time.perf_counter() - total_start) * 1000

    return BatchDetectionResult(
        total_images=len(results),
        total_inference_time_ms=round(total_ms, 2),
        results=results,
    )


@router.post(
    "/detect/async",
    response_model=AsyncTaskResponse,
    responses={503: {"model": ErrorResponse}},
    summary="Submit async detection task",
    description="Queue an image for background processing via Redis. Poll the task status endpoint for results.",
)
async def detect_async(
    file: UploadFile = File(...),
    confidence: float = Query(default=settings.CONFIDENCE_THRESHOLD, ge=0.01, le=1.0),
    iou: float = Query(default=settings.IOU_THRESHOLD, ge=0.01, le=1.0),
):
    if not RedisService.is_available():
        raise HTTPException(status_code=503, detail="Redis not available. Use /detect for synchronous processing.")

    if not validate_image_file(file.filename):
        raise HTTPException(status_code=400, detail="Unsupported image format.")

    image_bytes = await file.read()
    task_id = RedisService.enqueue_task(image_bytes, file.filename, confidence, iou)

    if task_id is None:
        raise HTTPException(status_code=503, detail="Failed to enqueue task.")

    return AsyncTaskResponse(task_id=task_id)


@router.get(
    "/task/{task_id}",
    response_model=TaskStatusResponse,
    responses={404: {"model": ErrorResponse}},
    summary="Get async task status",
    description="Check the status of an async detection task. Returns result when completed.",
)
async def get_task_status(task_id: str):
    if not RedisService.is_available():
        raise HTTPException(status_code=503, detail="Redis not available.")

    status = RedisService.get_task_status(task_id)
    if status is None:
        raise HTTPException(status_code=404, detail=f"Task {task_id} not found or expired.")

    return TaskStatusResponse(
        task_id=task_id,
        status=status.get("status", "unknown"),
        result=status.get("result"),
        error=status.get("error"),
    )
