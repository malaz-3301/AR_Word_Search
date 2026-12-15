
import cv2
import numpy as np
import math


def _validate_image(image):
    """Validate grayscale or BGR uint8 image."""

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


def create_motion_blur_kernel(kernel_size=15, angle=0):
    """
    Create a normalized linear motion blur kernel.

    Parameters:
        kernel_size: Odd kernel dimension.
        angle: Motion direction in degrees.
               0   = horizontal
               45  = diagonal
               90  = vertical

    Returns:
        Normalized 2D float32 kernel.
    """

    if (
        not isinstance(kernel_size, int)
        or kernel_size <= 1
        or kernel_size % 2 == 0
    ):
        raise ValueError(
            "kernel_size must be an odd integer greater than 1."
        )

    if not isinstance(angle, (int, float)):
        raise TypeError("angle must be numeric.")

    if not math.isfinite(angle):
        raise ValueError("angle must be finite.")

    kernel = np.zeros(
        (kernel_size, kernel_size),
        dtype=np.float32
    )

    center = kernel_size // 2
    half_length = center

    radians = math.radians(angle)

    dx = half_length * math.cos(radians)
    dy = half_length * math.sin(radians)

    # Calculate line endpoints around the center.
    point1 = (
        int(round(center - dx)),
        int(round(center - dy))
    )

    point2 = (
        int(round(center + dx)),
        int(round(center + dy))
    )

    # Draw the motion direction inside the kernel.
    cv2.line(
        kernel,
        point1,
        point2,
        color=1.0,
        thickness=1,
        lineType=cv2.LINE_8
    )

    kernel_sum = float(kernel.sum())

    if kernel_sum <= 0:
        raise RuntimeError("Invalid motion blur kernel.")

    # Normalize the kernel so its sum equals 1.
    kernel /= kernel_sum

    return kernel


def motion_blur(image, kernel_size=15, angle=0):
    """
    Apply synthetic motion blur to an image.

    The input dimensions are preserved.

    Parameters:
        image: Grayscale or BGR uint8 image.
        kernel_size: Motion kernel size.
        angle: Motion direction in degrees.

    Returns:
        Motion-blurred image.
    """

    _validate_image(image)

    kernel = create_motion_blur_kernel(
        kernel_size=kernel_size,
        angle=angle
    )

    blurred = cv2.filter2D(
        image,
        ddepth=-1,
        kernel=kernel,
        borderType=cv2.BORDER_REFLECT101
    )

    return blurred
