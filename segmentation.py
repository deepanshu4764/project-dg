"""Basic segmentation using block-wise frequency features."""

import cv2
import numpy as np

from transforms import dct2
from utils import to_grayscale


def segment_by_frequency(
    image: np.ndarray, block_size: int = 16, energy_percentile: float = 75.0
) -> np.ndarray:
    """
    Segment textured/high-detail regions using high-frequency DCT energy.

    The image is divided into blocks. Each block's high-frequency energy is used
    as a feature. Blocks above a percentile threshold are labeled foreground.
    """
    gray = to_grayscale(image)
    h, w = gray.shape

    block_size = max(4, int(block_size))
    if block_size % 2 != 0:
        block_size += 1

    pad_h = (block_size - (h % block_size)) % block_size
    pad_w = (block_size - (w % block_size)) % block_size
    padded = cv2.copyMakeBorder(
        gray, 0, pad_h, 0, pad_w, borderType=cv2.BORDER_REFLECT
    )

    ph, pw = padded.shape
    rows = ph // block_size
    cols = pw // block_size
    energy_map = np.zeros((rows, cols), dtype=np.float32)

    low_region = max(1, block_size // 4)
    for r in range(rows):
        for c in range(cols):
            block = padded[
                r * block_size : (r + 1) * block_size,
                c * block_size : (c + 1) * block_size,
            ].astype(np.float32)
            coeff = dct2(block)
            coeff[:low_region, :low_region] = 0.0
            energy_map[r, c] = float(np.sum(np.abs(coeff)))

    percentile = float(np.clip(energy_percentile, 0.0, 100.0))
    threshold = np.percentile(energy_map, percentile)
    coarse_mask = (energy_map >= threshold).astype(np.uint8) * 255

    expanded_mask = np.kron(
        coarse_mask, np.ones((block_size, block_size), dtype=np.uint8)
    )
    mask = expanded_mask[:h, :w]

    # Light cleanup to remove isolated pixels and fill tiny holes.
    kernel = np.ones((3, 3), dtype=np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    return mask


def overlay_segmentation(
    image: np.ndarray,
    mask: np.ndarray,
    color: tuple = (0, 255, 0),
    alpha: float = 0.45,
) -> np.ndarray:
    """
    Overlay segmentation mask on the original image with a color tint.

    Returns a colorful BGR image for easier visual interpretation.
    """
    if image.ndim == 2:
        base = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    else:
        base = image.copy()

    overlay = base.copy()
    overlay[mask > 0] = color
    return cv2.addWeighted(overlay, float(alpha), base, 1.0 - float(alpha), 0.0)
