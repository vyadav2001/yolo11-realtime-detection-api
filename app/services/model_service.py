"""
Model service: handles YOLO11 model loading and inference.
Supports both PyTorch and ONNX Runtime backends.
"""

import time
import numpy as np
import cv2
from typing import List, Optional
from pathlib import Path

from app.core.config import settings
from app.core.logger import setup_logger
from app.models.schemas import DetectionBox, DetectionResult

logger = setup_logger(__name__)


class ModelService:
    _model = None
    _onnx_session = None
    _backend = None
    _class_names = None

    @classmethod
    def load_model(cls):
        """Load YOLO11 model based on configured backend."""
        cls._backend = settings.INFERENCE_BACKEND

        if cls._backend == "onnx":
            cls._load_onnx()
        else:
            cls._load_pytorch()

    @classmethod
    def _load_pytorch(cls):
        """Load model using Ultralytics PyTorch backend."""
        from ultralytics import YOLO
        cls._model = YOLO(settings.MODEL_VARIANT)
        cls._class_names = cls._model.names
        logger.info(f"PyTorch model loaded: {settings.MODEL_VARIANT}")

    @classmethod
    def _load_onnx(cls):
        """Load ONNX-exported model for optimized inference."""
        import onnxruntime as ort

        onnx_path = Path(settings.ONNX_MODEL_PATH)
        if not onnx_path.exists():
            logger.info("ONNX model not found. Exporting from PyTorch...")
            cls._export_to_onnx()

        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        available = ort.get_available_providers()
        providers = [p for p in providers if p in available]

        cls._onnx_session = ort.InferenceSession(str(onnx_path), providers=providers)
        logger.info(f"ONNX model loaded: {onnx_path} (providers: {providers})")

        # Load class names from ultralytics
        from ultralytics import YOLO
        temp_model = YOLO(settings.MODEL_VARIANT)
        cls._class_names = temp_model.names
        del temp_model

    @classmethod
    def _export_to_onnx(cls):
        """Export PyTorch model to ONNX format."""
        from ultralytics import YOLO

        Path(settings.ONNX_MODEL_PATH).parent.mkdir(parents=True, exist_ok=True)
        model = YOLO(settings.MODEL_VARIANT)
        model.export(format="onnx", imgsz=settings.MAX_IMAGE_SIZE)

        # Move exported file to configured path
        default_export = Path(settings.MODEL_VARIANT).with_suffix(".onnx")
        if default_export.exists():
            default_export.rename(settings.ONNX_MODEL_PATH)

        logger.info(f"Model exported to ONNX: {settings.ONNX_MODEL_PATH}")

    @classmethod
    def is_loaded(cls) -> bool:
        if cls._backend == "onnx":
            return cls._onnx_session is not None
        return cls._model is not None

    @classmethod
    def predict(
        cls,
        image: np.ndarray,
        image_name: str = "image",
        confidence: Optional[float] = None,
        iou: Optional[float] = None,
    ) -> DetectionResult:
        """
        Run object detection on a single image.

        Args:
            image: BGR numpy array
            image_name: name identifier for the image
            confidence: override default confidence threshold
            iou: override default IoU threshold

        Returns:
            DetectionResult with bounding boxes and metadata
        """
        conf = confidence or settings.CONFIDENCE_THRESHOLD
        iou_thresh = iou or settings.IOU_THRESHOLD
        h, w = image.shape[:2]

        start = time.perf_counter()

        if cls._backend == "onnx":
            detections = cls._predict_onnx(image, conf, iou_thresh)
        else:
            detections = cls._predict_pytorch(image, conf, iou_thresh)

        elapsed_ms = (time.perf_counter() - start) * 1000

        return DetectionResult(
            image_name=image_name,
            image_width=w,
            image_height=h,
            inference_time_ms=round(elapsed_ms, 2),
            num_detections=len(detections),
            detections=detections,
        )

    @classmethod
    def _predict_pytorch(cls, image: np.ndarray, conf: float, iou: float) -> List[DetectionBox]:
        """Run inference using Ultralytics PyTorch backend."""
        results = cls._model.predict(
            image,
            conf=conf,
            iou=iou,
            imgsz=settings.MAX_IMAGE_SIZE,
            verbose=False,
        )

        detections = []
        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue
            for i in range(len(boxes)):
                xyxy = boxes.xyxy[i].cpu().numpy()
                detections.append(DetectionBox(
                    class_id=int(boxes.cls[i].item()),
                    class_name=cls._class_names[int(boxes.cls[i].item())],
                    confidence=round(float(boxes.conf[i].item()), 4),
                    x_min=round(float(xyxy[0]), 2),
                    y_min=round(float(xyxy[1]), 2),
                    x_max=round(float(xyxy[2]), 2),
                    y_max=round(float(xyxy[3]), 2),
                ))
        return detections

    @classmethod
    def _predict_onnx(cls, image: np.ndarray, conf: float, iou: float) -> List[DetectionBox]:
        """Run inference using ONNX Runtime for optimized performance."""
        # Preprocess
        input_size = settings.MAX_IMAGE_SIZE
        h_orig, w_orig = image.shape[:2]
        scale = min(input_size / h_orig, input_size / w_orig)
        new_w, new_h = int(w_orig * scale), int(h_orig * scale)

        resized = cv2.resize(image, (new_w, new_h))
        padded = np.full((input_size, input_size, 3), 114, dtype=np.uint8)
        padded[:new_h, :new_w] = resized

        blob = padded.astype(np.float32) / 255.0
        blob = blob.transpose(2, 0, 1)[np.newaxis, ...]

        # Inference
        input_name = cls._onnx_session.get_inputs()[0].name
        outputs = cls._onnx_session.run(None, {input_name: blob})

        # Postprocess (YOLO11 output: [1, num_classes+4, num_anchors])
        output = outputs[0]
        if output.shape[1] < output.shape[2]:
            output = output.transpose(0, 2, 1)

        predictions = output[0]  # [num_anchors, num_classes+4]

        detections = []
        for pred in predictions:
            x_center, y_center, w, h = pred[:4]
            class_scores = pred[4:]
            class_id = int(np.argmax(class_scores))
            score = float(class_scores[class_id])

            if score < conf:
                continue

            # Convert to original image coordinates
            x1 = (x_center - w / 2) / scale
            y1 = (y_center - h / 2) / scale
            x2 = (x_center + w / 2) / scale
            y2 = (y_center + h / 2) / scale

            x1 = max(0, min(x1, w_orig))
            y1 = max(0, min(y1, h_orig))
            x2 = max(0, min(x2, w_orig))
            y2 = max(0, min(y2, h_orig))

            detections.append(DetectionBox(
                class_id=class_id,
                class_name=cls._class_names.get(class_id, f"class_{class_id}"),
                confidence=round(score, 4),
                x_min=round(x1, 2),
                y_min=round(y1, 2),
                x_max=round(x2, 2),
                y_max=round(y2, 2),
            ))

        # NMS
        if detections:
            detections = cls._nms(detections, iou)

        return detections

    @staticmethod
    def _nms(detections: List[DetectionBox], iou_threshold: float) -> List[DetectionBox]:
        """Apply Non-Maximum Suppression."""
        if not detections:
            return []

        boxes = np.array([[d.x_min, d.y_min, d.x_max, d.y_max] for d in detections])
        scores = np.array([d.confidence for d in detections])
        indices = cv2.dnn.NMSBoxes(
            boxes.tolist(),
            scores.tolist(),
            score_threshold=0.0,
            nms_threshold=iou_threshold,
        )
        if len(indices) > 0:
            indices = indices.flatten()
            return [detections[i] for i in indices]
        return detections
