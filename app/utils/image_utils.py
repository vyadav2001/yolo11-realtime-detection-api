"""
Image processing utilities.
"""

import cv2
import numpy as np
from fastapi import UploadFile


async def read_image(file: UploadFile) -> np.ndarray:
    """Read an uploaded file into a BGR numpy array."""
    contents = await file.read()
    return bytes_to_image(contents)


def bytes_to_image(data: bytes) -> np.ndarray:
    """Convert raw bytes to a BGR numpy array."""
    nparr = np.frombuffer(data, np.uint8)
    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Could not decode image. Ensure the file is a valid image format.")
    return image


def validate_image_file(filename: str) -> bool:
    """Check if the file extension is a supported image format."""
    allowed = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}
    ext = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    return ext in allowed
