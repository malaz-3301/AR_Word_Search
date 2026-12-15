
import numpy as np


def _validate_image(image):
    """
    Validate an input image.

    Supported:
        Grayscale: (H, W)
        Color:     (H, W, 3)
    """

    if image is None:
        raise ValueError("Input image cannot be None.")

    if not isinstance(image, np.ndarray):
        raise TypeError("Input must be a NumPy array.")

    if image.size == 0:
        raise ValueError("Input image is empty.")

    if image.dtype != np.uint8:
        raise TypeError("Input image must have uint8 data type.")

    if image.ndim not in (2, 3):
        raise ValueError("Image must be grayscale or color.")

    if image.ndim == 3 and image.shape[2] != 3:
        raise ValueError("Color image must have 3 channels.")

    return image


def add_gaussian_noise(image, mean=0.0, sigma=15.0, seed=42):
    """
    Add reproducible Gaussian noise to an image.

    Parameters:
        image: Input image (uint8).
        mean: Mean of the Gaussian noise.
        sigma: Standard deviation of the noise.
        seed: Random seed for reproducibility.

    Returns:
        Noisy image (uint8).
    """

    image = _validate_image(image)

    if sigma < 0:
        raise ValueError("sigma must be non-negative.")

    rng = np.random.default_rng(seed)

    # Convert image to float before adding noise.
    image_float = image.astype(np.float32)

    noise = rng.normal(
        loc=mean,
        scale=sigma,
        size=image.shape
    ).astype(np.float32)

    noisy_image = image_float + noise

    # Keep pixel values in the valid uint8 range.
    noisy_image = np.clip(
        noisy_image,
        0,
        255
    ).astype(np.uint8)

    return noisy_image


def add_salt_pepper_noise(
    image,
    amount=0.01,
    salt_ratio=0.5,
    seed=43
):
    """
    Add Salt and Pepper impulse noise.

    Parameters:
        image: Input image (uint8).
        amount: Fraction of image pixels to corrupt.
        salt_ratio: Fraction of corrupted pixels that become white.
        seed: Random seed for reproducibility.

    Returns:
        Noisy image (uint8).
    """

    image = _validate_image(image)

    if not 0 <= amount <= 1:
        raise ValueError("amount must be between 0 and 1.")

    if not 0 <= salt_ratio <= 1:
        raise ValueError("salt_ratio must be between 0 and 1.")

    height, width = image.shape[:2]

    total_pixels = height * width

    corrupted_count = int(round(
        amount * total_pixels
    ))

    rng = np.random.default_rng(seed)

    noisy_image = image.copy()

    if corrupted_count == 0:
        return noisy_image

    # Select unique pixel locations.
    selected_indices = rng.choice(
        total_pixels,
        size=corrupted_count,
        replace=False
    )

    rows, cols = np.unravel_index(
        selected_indices,
        (height, width)
    )

    # Split corrupted pixels into salt and pepper.
    salt_count = int(round(
        corrupted_count * salt_ratio
    ))

    # White pixels (Salt).
    noisy_image[
        rows[:salt_count],
        cols[:salt_count]
    ] = 255

    # Black pixels (Pepper).
    noisy_image[
        rows[salt_count:],
        cols[salt_count:]
    ] = 0

    return noisy_image
