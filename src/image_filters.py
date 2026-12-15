
import cv2
import numpy as np


def _validate_image(image):
    """Validate a uint8 grayscale or BGR image."""

    if image is None:
        raise ValueError("Input image cannot be None.")

    if not isinstance(image, np.ndarray):
        raise TypeError("Input must be a NumPy array.")

    if image.size == 0:
        raise ValueError("Input image is empty.")

    if image.dtype != np.uint8:
        raise TypeError("Input image must have uint8 data type.")

    if image.ndim not in (2, 3):
        raise ValueError("Expected grayscale or BGR image.")

    if image.ndim == 3 and image.shape[2] != 3:
        raise ValueError("Color image must have 3 channels.")

    return image


def gaussian_filter(image, kernel_size=(5, 5), sigma_x=0):
    """
    Apply Gaussian smoothing.

    Parameters:
        image: Grayscale or BGR uint8 image.
        kernel_size: Odd kernel dimensions (width, height).
        sigma_x: Gaussian standard deviation in X direction.
    """

    _validate_image(image)

    if (
        len(kernel_size) != 2
        or any(not isinstance(k, int) or k <= 0 or k % 2 == 0
               for k in kernel_size)
    ):
        raise ValueError("Gaussian kernel dimensions must be positive odd integers.")

    if sigma_x < 0:
        raise ValueError("sigma_x cannot be negative.")

    return cv2.GaussianBlur(
        image,
        kernel_size,
        sigmaX=sigma_x
    )


def median_filter(image, kernel_size=5):
    """
    Apply Median filtering.

    Parameters:
        image: Grayscale or BGR uint8 image.
        kernel_size: Odd integer greater than 1.
    """

    _validate_image(image)

    if (
        not isinstance(kernel_size, int)
        or kernel_size <= 1
        or kernel_size % 2 == 0
    ):
        raise ValueError("Median kernel size must be an odd integer greater than 1.")

    return cv2.medianBlur(
        image,
        kernel_size
    )


def bilateral_filter(
    image,
    diameter=9,
    sigma_color=75,
    sigma_space=75
):
    """
    Apply edge-preserving Bilateral filtering.

    Parameters:
        image: Grayscale or BGR uint8 image.
        diameter: Diameter of the pixel neighborhood.
        sigma_color: Filter sigma in color/intensity space.
        sigma_space: Filter sigma in coordinate space.
    """

    _validate_image(image)

    if not isinstance(diameter, int) or diameter <= 0:
        raise ValueError("Diameter must be a positive integer.")

    if sigma_color <= 0 or sigma_space <= 0:
        raise ValueError("Bilateral sigma values must be positive.")

    return cv2.bilateralFilter(
        image,
        d=diameter,
        sigmaColor=sigma_color,
        sigmaSpace=sigma_space
    )
