"""Utility helpers for image I/O, conversion, and visualization."""

from typing import Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np


def load_image(path: str, grayscale: bool = False) -> np.ndarray:
    """Load an image from disk and return it as a NumPy array."""
    flag = cv2.IMREAD_GRAYSCALE if grayscale else cv2.IMREAD_COLOR
    image = cv2.imread(path, flag)
    if image is None:
        raise FileNotFoundError(f"Unable to read image: {path}")
    return image


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert BGR image to grayscale if needed."""
    if image.ndim == 2:
        return image
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def normalize_to_uint8(image: np.ndarray) -> np.ndarray:
    """Clip and cast image to 8-bit unsigned format."""
    return np.clip(image, 0, 255).astype(np.uint8)


def ensure_even_dimensions(image: np.ndarray) -> np.ndarray:
    """
    Ensure image has even width and height.
    DCT/Haar block operations are easier and safer on even-sized arrays.
    """
    h, w = image.shape[:2]
    h_even = h if h % 2 == 0 else h - 1
    w_even = w if w % 2 == 0 else w - 1
    return image[:h_even, :w_even]


def resize_with_aspect(image: np.ndarray, max_size: Tuple[int, int]) -> np.ndarray:
    """Resize image while preserving aspect ratio."""
    max_w, max_h = max_size
    h, w = image.shape[:2]
    scale = min(max_w / max(w, 1), max_h / max(h, 1), 1.0)
    new_size = (int(w * scale), int(h * scale))
    return cv2.resize(image, new_size, interpolation=cv2.INTER_AREA)


def show_comparison(
    original: np.ndarray,
    processed: np.ndarray,
    title_original: str = "Original",
    title_processed: str = "Processed",
) -> None:
    """Display original and processed images side by side using Matplotlib."""
    plt.figure(figsize=(10, 4))

    plt.subplot(1, 2, 1)
    plt.title(title_original)
    if original.ndim == 2:
        plt.imshow(original, cmap="gray")
    else:
        plt.imshow(cv2.cvtColor(original, cv2.COLOR_BGR2RGB))
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.title(title_processed)
    if processed.ndim == 2:
        plt.imshow(processed, cmap="gray")
    else:
        plt.imshow(cv2.cvtColor(processed, cv2.COLOR_BGR2RGB))
    plt.axis("off")

    plt.tight_layout()
    plt.show()
