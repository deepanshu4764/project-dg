"""Quality and compression metrics used in the project."""

from typing import Dict

import numpy as np


def mse(original: np.ndarray, processed: np.ndarray) -> float:
    """Compute Mean Squared Error between two images."""
    original = np.asarray(original, dtype=np.float32)
    processed = np.asarray(processed, dtype=np.float32)
    if original.shape != processed.shape:
        raise ValueError(
            f"Shape mismatch in MSE: {original.shape} vs {processed.shape}"
        )
    return float(np.mean((original - processed) ** 2))


def psnr(original: np.ndarray, processed: np.ndarray, max_pixel: float = 255.0) -> float:
    """Compute Peak Signal-to-Noise Ratio in dB."""
    err = mse(original, processed)
    if err == 0:
        return float("inf")
    return float(20 * np.log10(max_pixel / np.sqrt(err)))


def compression_ratio(original_size: int, compressed_size: int) -> float:
    """
    Compute compression ratio as original/compressed.

    Here, size refers to number of coefficients kept for a simple educational metric.
    """
    if compressed_size <= 0:
        return float("inf")
    return float(original_size) / float(compressed_size)


def evaluate_quality(original: np.ndarray, processed: np.ndarray) -> Dict[str, float]:
    """Return MSE and PSNR as a dictionary."""
    return {
        "mse": mse(original, processed),
        "psnr": psnr(original, processed),
    }
