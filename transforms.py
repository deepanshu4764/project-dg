"""Frequency-domain transforms: DCT and 1-level Haar wavelet."""

import cv2
import numpy as np

from utils import ensure_even_dimensions


def dct2(image: np.ndarray) -> np.ndarray:
    """Compute 2D DCT using OpenCV."""
    image = ensure_even_dimensions(image).astype(np.float32)
    return cv2.dct(image)


def idct2(coefficients: np.ndarray) -> np.ndarray:
    """Compute inverse 2D DCT using OpenCV."""
    return cv2.idct(coefficients.astype(np.float32))


def haar2(image: np.ndarray) -> np.ndarray:
    """Compute one-level 2D Haar transform for a grayscale image."""
    image = ensure_even_dimensions(image).astype(np.float32)
    h, w = image.shape
    half_w = w // 2
    half_h = h // 2

    temp = np.zeros_like(image, dtype=np.float32)
    transformed = np.zeros_like(image, dtype=np.float32)

    for r in range(h):
        for c in range(half_w):
            a = image[r, 2 * c]
            b = image[r, 2 * c + 1]
            temp[r, c] = (a + b) / 2.0
            temp[r, c + half_w] = (a - b) / 2.0

    for c in range(w):
        for r in range(half_h):
            a = temp[2 * r, c]
            b = temp[2 * r + 1, c]
            transformed[r, c] = (a + b) / 2.0
            transformed[r + half_h, c] = (a - b) / 2.0

    return transformed


def inverse_haar2(coefficients: np.ndarray) -> np.ndarray:
    """Reconstruct image from one-level 2D Haar coefficients."""
    coefficients = ensure_even_dimensions(coefficients).astype(np.float32)
    h, w = coefficients.shape
    half_w = w // 2
    half_h = h // 2

    temp = np.zeros_like(coefficients, dtype=np.float32)
    reconstructed = np.zeros_like(coefficients, dtype=np.float32)

    for c in range(w):
        for r in range(half_h):
            avg = coefficients[r, c]
            diff = coefficients[r + half_h, c]
            temp[2 * r, c] = avg + diff
            temp[2 * r + 1, c] = avg - diff

    for r in range(h):
        for c in range(half_w):
            avg = temp[r, c]
            diff = temp[r, c + half_w]
            reconstructed[r, 2 * c] = avg + diff
            reconstructed[r, 2 * c + 1] = avg - diff

    return reconstructed


def apply_transform(image: np.ndarray, transform: str = "dct") -> np.ndarray:
    """Apply selected transform: 'dct' or 'haar'."""
    transform = transform.lower()
    if transform == "dct":
        return dct2(image)
    if transform == "haar":
        return haar2(image)
    raise ValueError("Unsupported transform. Use 'dct' or 'haar'.")


def reconstruct_from_transform(
    coefficients: np.ndarray, transform: str = "dct"
) -> np.ndarray:
    """Reconstruct image from selected transform coefficients."""
    transform = transform.lower()
    if transform == "dct":
        return idct2(coefficients)
    if transform == "haar":
        return inverse_haar2(coefficients)
    raise ValueError("Unsupported transform. Use 'dct' or 'haar'.")
