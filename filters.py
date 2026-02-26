"""Frequency domain filtering operations: smoothing and sharpening."""

import numpy as np

from transforms import dct2, idct2
from utils import ensure_even_dimensions, normalize_to_uint8


def _low_frequency_mask(shape: tuple, keep_fraction: float) -> np.ndarray:
    """Create a rectangular low-frequency mask around the DCT origin."""
    keep_fraction = float(np.clip(keep_fraction, 0.01, 1.0))
    h, w = shape
    h_keep = max(1, int(h * keep_fraction))
    w_keep = max(1, int(w * keep_fraction))

    mask = np.zeros((h, w), dtype=np.float32)
    mask[:h_keep, :w_keep] = 1.0
    return mask


def _low_pass_channel(channel: np.ndarray, keep_fraction: float) -> np.ndarray:
    """Apply low-pass DCT filtering to one channel."""
    coeff = dct2(channel)
    mask = _low_frequency_mask(coeff.shape, keep_fraction)
    return idct2(coeff * mask)


def _high_pass_channel(channel: np.ndarray, keep_fraction: float, alpha: float) -> np.ndarray:
    """Apply high-frequency emphasis in DCT domain to one channel."""
    coeff = dct2(channel)
    mask = _low_frequency_mask(coeff.shape, keep_fraction)
    high_frequency = coeff * (1.0 - mask)
    enhanced_coeff = coeff + float(alpha) * high_frequency
    return idct2(enhanced_coeff)


def low_pass_dct(image: np.ndarray, keep_fraction: float = 0.2) -> np.ndarray:
    """
    Smooth image by keeping only low-frequency DCT coefficients.

    Smaller keep_fraction means stronger smoothing.
    """
    work_image = ensure_even_dimensions(image)
    if work_image.ndim == 2:
        return normalize_to_uint8(_low_pass_channel(work_image, keep_fraction))

    channels = []
    for idx in range(work_image.shape[2]):
        channel = work_image[:, :, idx]
        channels.append(_low_pass_channel(channel, keep_fraction))
    reconstructed = np.stack(channels, axis=2)
    return normalize_to_uint8(reconstructed)


def high_pass_dct(
    image: np.ndarray, keep_fraction: float = 0.2, alpha: float = 1.0
) -> np.ndarray:
    """
    Sharpen image using high-frequency emphasis in DCT domain.

    alpha controls how much high-frequency information is amplified.
    """
    work_image = ensure_even_dimensions(image)
    if work_image.ndim == 2:
        return normalize_to_uint8(_high_pass_channel(work_image, keep_fraction, alpha))

    channels = []
    for idx in range(work_image.shape[2]):
        channel = work_image[:, :, idx]
        channels.append(_high_pass_channel(channel, keep_fraction, alpha))
    reconstructed = np.stack(channels, axis=2)
    return normalize_to_uint8(reconstructed)
