"""
Redis queue worker: polls detection tasks and processes them.
Run standalone: python worker.py
"""

import json
import time

import redis

from app.core.config import settings
from app.core.logger import setup_logger
from app.services.model_service import ModelService
from app.services.redis_service import RedisService
from app.utils.image_utils import bytes_to_image

logger = setup_logger("worker")


def process_task(task_id: str):
    """Process a single detection task from the queue."""
    client = redis.from_url(settings.REDIS_URL, decode_responses=True)
    raw_client = redis.from_url(settings.REDIS_URL, decode_responses=False)

    meta_raw = client.get(f"task:{task_id}:meta")
    if meta_raw is None:
        logger.warning(f"Task {task_id}: metadata not found, skipping.")
        return

    meta = json.loads(meta_raw)
    image_bytes = raw_client.get(f"task:{task_id}:image")
    if image_bytes is None:
        RedisService.store_error(task_id, "Image data expired or not found.")
        return

    try:
        image = bytes_to_image(image_bytes)
        result = ModelService.predict(
            image,
            image_name=meta.get("image_name", "unknown"),
            confidence=meta.get("confidence", settings.CONFIDENCE_THRESHOLD),
            iou=meta.get("iou", settings.IOU_THRESHOLD),
        )
        RedisService.store_result(task_id, result.model_dump())
        logger.info(f"Task {task_id}: completed ({result.num_detections} detections, {result.inference_time_ms}ms)")

    except Exception as e:
        logger.error(f"Task {task_id}: failed with error: {e}")
        RedisService.store_error(task_id, str(e))


def run_worker():
    """Main worker loop: poll Redis queue and process tasks."""
    logger.info("Starting detection worker...")
    ModelService.load_model()
    logger.info(f"Model loaded. Backend: {settings.INFERENCE_BACKEND}")

    client = redis.from_url(settings.REDIS_URL, decode_responses=True)

    while True:
        try:
            # Blocking pop with 5 second timeout
            result = client.brpop(settings.QUEUE_NAME, timeout=5)
            if result:
                _, task_id = result
                logger.info(f"Processing task: {task_id}")
                process_task(task_id)
        except redis.ConnectionError:
            logger.warning("Redis connection lost. Retrying in 5 seconds...")
            time.sleep(5)
        except KeyboardInterrupt:
            logger.info("Worker shutting down.")
            break
        except Exception as e:
            logger.error(f"Worker error: {e}")
            time.sleep(1)


if __name__ == "__main__":
    run_worker()
