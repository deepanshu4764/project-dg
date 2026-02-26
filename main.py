"""
Main entry point for the Frequency Domain Based Image Processing System.

Use GUI mode for interactive testing or demo mode for a quick CLI showcase.
"""

import argparse
import os

from compression import dct_compress
from filters import high_pass_dct, low_pass_dct
from gui import run_gui
from metrics import mse, psnr
from segmentation import overlay_segmentation, segment_by_frequency
from utils import load_image, show_comparison


def run_demo(image_path: str) -> None:
    """Run a compact end-to-end demonstration on one image."""
    image = load_image(image_path, grayscale=False)
    smoothed = low_pass_dct(image, keep_fraction=0.18)
    sharpened = high_pass_dct(image, keep_fraction=0.20, alpha=1.2)
    compressed, _, ratio, retained = dct_compress(image, threshold=12.0)
    mask = segment_by_frequency(image, block_size=16, energy_percentile=75.0)
    segmented = overlay_segmentation(image, mask)

    ref_smooth = image[: smoothed.shape[0], : smoothed.shape[1]]
    ref_sharp = image[: sharpened.shape[0], : sharpened.shape[1]]
    ref_comp = image[: compressed.shape[0], : compressed.shape[1]]

    print("=== Frequency Domain Demo Results ===")
    print(
        f"Smoothing -> MSE: {mse(ref_smooth, smoothed):.4f}, "
        f"PSNR: {psnr(ref_smooth, smoothed):.2f} dB"
    )
    print(
        f"Sharpening -> MSE: {mse(ref_sharp, sharpened):.4f}, "
        f"PSNR: {psnr(ref_sharp, sharpened):.2f} dB"
    )
    print(
        "Compression -> "
        f"MSE: {mse(ref_comp, compressed):.4f}, "
        f"PSNR: {psnr(ref_comp, compressed):.2f} dB, "
        f"Compression Ratio: {ratio:.2f}:1, "
        f"Retained Coefficients: {retained:.2f}%"
    )

    show_comparison(ref_smooth, smoothed, "Original", "Smoothed (Low-Pass DCT, Color)")
    show_comparison(
        ref_sharp, sharpened, "Original", "Sharpened (High-Frequency Boost, Color)"
    )
    show_comparison(ref_comp, compressed, "Original", "Compressed (DCT Threshold, Color)")
    show_comparison(image, segmented, "Original", "Segmented (Color Overlay)")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Frequency Domain Based Image Processing System"
    )
    parser.add_argument(
        "--mode",
        choices=["gui", "demo"],
        default="gui",
        help="Run interactive GUI or command-line demo.",
    )
    parser.add_argument(
        "--image",
        default=os.path.join("sample_images", "sample.jpg"),
        help="Path to input image for demo mode.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.mode == "gui":
        run_gui()
    else:
        run_demo(args.image)
