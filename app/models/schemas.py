"""
Pydantic schemas for API request/response validation.
"""

from typing import List, Optional
from pydantic import BaseModel, Field


class DetectionBox(BaseModel):
    class_id: int = Field(..., description="Class index")
    class_name: str = Field(..., description="Human-readable class name")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Detection confidence score")
    x_min: float = Field(..., description="Bounding box top-left x")
    y_min: float = Field(..., description="Bounding box top-left y")
    x_max: float = Field(..., description="Bounding box bottom-right x")
    y_max: float = Field(..., description="Bounding box bottom-right y")


class DetectionResult(BaseModel):
    image_name: str
    image_width: int
    image_height: int
    inference_time_ms: float = Field(..., description="Inference time in milliseconds")
    num_detections: int
    detections: List[DetectionBox]


class BatchDetectionResult(BaseModel):
    total_images: int
    total_inference_time_ms: float
    results: List[DetectionResult]


class AsyncTaskResponse(BaseModel):
    task_id: str
    status: str = "queued"
    message: str = "Task submitted. Poll /api/v1/task/{task_id} for results."


class TaskStatusResponse(BaseModel):
    task_id: str
    status: str
    result: Optional[DetectionResult] = None
    error: Optional[str] = None


class ErrorResponse(BaseModel):
    error: str
    detail: str
