
import math
import numpy as np


def calculate_psnr(reference, processed, max_value=255.0):
    """
    Calculate Peak Signal-to-Noise Ratio (PSNR).

    Both images must have identical dimensions.
    Higher PSNR means greater pixel-level similarity
    to the reference image.
    """

    if reference is None or processed is None:
        raise ValueError("Images cannot be None.")

    if reference.shape != processed.shape:
        raise ValueError("Images must have identical shapes.")

    if reference.dtype != np.uint8 or processed.dtype != np.uint8:
        raise TypeError("Both images must have uint8 data type.")

    if max_value <= 0:
        raise ValueError("max_value must be positive.")

    reference_float = reference.astype(np.float64)
    processed_float = processed.astype(np.float64)

    mse = np.mean(
        (reference_float - processed_float) ** 2
    )

    if mse == 0:
        return float("inf")

    psnr = 10.0 * math.log10(
        (max_value ** 2) / mse
    )

    return psnr
