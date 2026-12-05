
import cv2
import numpy as np


def enhance_lowlight(image, method="clahe_gamma"):
    """
    Classical low-light enhancement.
    Input/output: uint8 BGR image.
    """
    if method == "identity":
        return image.copy()

    ycrcb = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
    y, cr, cb = cv2.split(ycrcb)

    if method in ("clahe", "clahe_gamma"):
        clahe = cv2.createCLAHE(
            clipLimit=2.0,
            tileGridSize=(8, 8),
        )
        y = clahe.apply(y)

    if method in ("gamma", "clahe_gamma"):
        gamma = 0.6
        normalized = y.astype(np.float32) / 255.0
        y = np.clip(
            255.0 * np.power(normalized, gamma),
            0, 255
        ).astype(np.uint8)

    if method not in ("gamma", "clahe", "clahe_gamma"):
        raise ValueError(f"Unknown method: {method}")

    enhanced = cv2.merge([y, cr, cb])
    return cv2.cvtColor(enhanced, cv2.COLOR_YCrCb2BGR)
