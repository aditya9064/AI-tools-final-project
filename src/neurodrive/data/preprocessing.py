"""Camera conversion shared by collection and future inference."""

import numpy as np


def metadrive_camera_to_rgb(image: np.ndarray) -> np.ndarray:
    """Convert MetaDrive's CPU BGR buffer into contiguous HWC RGB pixels."""
    if image.ndim != 3 or image.shape[-1] != 3:
        raise ValueError("Camera conversion requires an HxWx3 array.")
    if image.dtype != np.uint8 and image.dtype != np.float32:
        raise ValueError("Camera conversion requires uint8 or float32 pixels.")
    if not np.isfinite(image).all():
        raise ValueError("Camera contains non-finite pixels.")
    if image.dtype == np.float32 and (image.min() < 0 or image.max() > 1):
        raise ValueError("Floating-point camera pixels must be normalized to [0, 1].")
    return image[..., ::-1].copy()
