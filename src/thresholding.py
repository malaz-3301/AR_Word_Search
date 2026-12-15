
import cv2
import numpy as np


def _validate_grayscale(image):
    """Validate a grayscale uint8 image."""

    if image is None:
        raise ValueError("Input image cannot be None.")

    if not isinstance(image, np.ndarray):
        raise TypeError("Input must be a NumPy array.")

    if image.size == 0:
        raise ValueError("Input image is empty.")

    if image.dtype != np.uint8:
        raise TypeError("Image must have uint8 data type.")

    if image.ndim != 2:
        raise ValueError("Expected a grayscale image.")


def otsu_threshold(image):
    """
    Apply global Otsu thresholding.

    Returns:
        binary_image, selected_threshold
    """

    _validate_grayscale(image)

    threshold_value, binary_image = cv2.threshold(
        image,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    return binary_image, threshold_value


def adaptive_gaussian_threshold(
    image,
    block_size=31,
    C=10
):
    """
    Apply Gaussian Adaptive Thresholding.

    Each local neighborhood gets its own threshold.

    Parameters:
        block_size: Odd neighborhood size greater than 1.
        C: Constant subtracted from the local weighted mean.

    Returns:
        Binary image.
    """

    _validate_grayscale(image)

    if (
        not isinstance(block_size, int)
        or block_size <= 1
        or block_size % 2 == 0
    ):
        raise ValueError(
            "block_size must be an odd integer greater than 1."
        )

    if not isinstance(C, (int, float)):
        raise TypeError("C must be numeric.")

    binary_image = cv2.adaptiveThreshold(
        image,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        block_size,
        C
    )

    return binary_image
