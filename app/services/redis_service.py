"""
Redis service: async task queuing and result caching.
Uses Redis for job queue management and result storage.
"""

import json
import uuid
from typing import Optional

import redis

from app.core.config import settings
from app.core.logger import setup_logger

logger = setup_logger(__name__)


class RedisService:
    _client: Optional[redis.Redis] = None

    @classmethod
    def get_client(cls) -> redis.Redis:
        if cls._client is None:
            try:
                cls._client = redis.from_url(
                    settings.REDIS_URL,
                    decode_responses=True,
                    socket_connect_timeout=5,
                )
                cls._client.ping()
                logger.info("Redis connected successfully")
            except redis.ConnectionError:
                logger.warning("Redis not available. Async features disabled.")
                cls._client = None
        return cls._client

    @classmethod
    def is_available(cls) -> bool:
        try:
            client = cls.get_client()
            return client is not None and client.ping()
        except Exception:
            return False

    @classmethod
    def enqueue_task(cls, image_bytes: bytes, image_name: str, confidence: float, iou: float) -> Optional[str]:
        """Submit a detection task to the Redis queue."""
        client = cls.get_client()
        if client is None:
            return None

        task_id = str(uuid.uuid4())
        task_data = {
            "task_id": task_id,
            "image_name": image_name,
            "confidence": confidence,
            "iou": iou,
            "status": "queued",
        }

        # Store task metadata
        client.set(f"task:{task_id}:meta", json.dumps(task_data), ex=settings.RESULT_TTL)
        # Store image bytes separately (binary)
        raw_client = redis.from_url(settings.REDIS_URL, decode_responses=False)
        raw_client.set(f"task:{task_id}:image", image_bytes, ex=settings.RESULT_TTL)
        # Push to queue
        client.lpush(settings.QUEUE_NAME, task_id)

        logger.info(f"Task {task_id} enqueued for {image_name}")
        return task_id

    @classmethod
    def get_task_status(cls, task_id: str) -> Optional[dict]:
        """Get the current status and result of a task."""
        client = cls.get_client()
        if client is None:
            return None

        meta = client.get(f"task:{task_id}:meta")
        if meta is None:
            return None

        data = json.loads(meta)

        result = client.get(f"task:{task_id}:result")
        if result:
            data["status"] = "completed"
            data["result"] = json.loads(result)

        error = client.get(f"task:{task_id}:error")
        if error:
            data["status"] = "failed"
            data["error"] = error

        return data

    @classmethod
    def store_result(cls, task_id: str, result: dict):
        """Store detection result for a completed task."""
        client = cls.get_client()
        if client is None:
            return

        client.set(f"task:{task_id}:result", json.dumps(result), ex=settings.RESULT_TTL)
        # Update meta status
        meta = client.get(f"task:{task_id}:meta")
        if meta:
            data = json.loads(meta)
            data["status"] = "completed"
            client.set(f"task:{task_id}:meta", json.dumps(data), ex=settings.RESULT_TTL)

    @classmethod
    def store_error(cls, task_id: str, error: str):
        """Store error for a failed task."""
        client = cls.get_client()
        if client is None:
            return
        client.set(f"task:{task_id}:error", error, ex=settings.RESULT_TTL)
