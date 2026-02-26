"""DCT-based image compression by thresholding small coefficients."""

from typing import Tuple

import numpy as np

from metrics import compression_ratio
from transforms import dct2, idct2
from utils import ensure_even_dimensions, normalize_to_uint8


def dct_compress(
    image: np.ndarray, threshold: float = 10.0
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """
    Compress image by zeroing DCT coefficients below threshold.

    Returns:
    - reconstructed uint8 image
    - compressed DCT coefficient matrix
    - compression ratio (original_coeffs / retained_coeffs)
    - retained coefficient percentage
    """
    threshold = max(0.0, float(threshold))
    work_image = ensure_even_dimensions(image)

    if work_image.ndim == 2:
        coeff = dct2(work_image)
        retain_mask = np.abs(coeff) >= threshold
        compressed_coeff = coeff * retain_mask
        reconstructed = normalize_to_uint8(idct2(compressed_coeff))

        total_coeff = coeff.size
        retained_coeff = int(np.count_nonzero(retain_mask))
        ratio = compression_ratio(total_coeff, retained_coeff)
        retained_percent = (retained_coeff / total_coeff) * 100.0
        return reconstructed, compressed_coeff, ratio, retained_percent

    channel_coeff = []
    channel_recon = []
    total_coeff = 0
    retained_coeff = 0

    for idx in range(work_image.shape[2]):
        coeff = dct2(work_image[:, :, idx])
        retain_mask = np.abs(coeff) >= threshold
        compressed = coeff * retain_mask

        channel_coeff.append(compressed)
        channel_recon.append(idct2(compressed))

        total_coeff += coeff.size
        retained_coeff += int(np.count_nonzero(retain_mask))

    compressed_coeff = np.stack(channel_coeff, axis=2).astype(np.float32)
    reconstructed = normalize_to_uint8(np.stack(channel_recon, axis=2))

    ratio = compression_ratio(total_coeff, retained_coeff)
    retained_percent = (retained_coeff / total_coeff) * 100.0
    return reconstructed, compressed_coeff, ratio, retained_percent
