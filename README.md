# Image Processing Studio — Frequency-Domain Image Analysis

Portfolio project · Maintained by [Deepanshu](https://github.com/deepanshu4764)

## Problem and engineering approach

Image enhancement and compression require balancing file size, detail and reconstruction quality. This desktop application demonstrates frequency-domain transformations, filtering and quantitative evaluation. Results depend on the source image and selected thresholds.

This project is an end-to-end academic implementation of image processing in the frequency domain using Python.  
It demonstrates transformation, filtering, compression, segmentation, reconstruction, and objective quality evaluation.

## Features

- Image Transform:
  - 2D DCT (`cv2.dct` / `cv2.idct`)
  - One-level Haar transform
- Frequency Domain Filtering:
  - Color-preserving smoothing with low-pass DCT masking
  - Color-preserving sharpening with high-frequency emphasis
- DCT-Based Compression:
  - Threshold small coefficients to zero
  - Reconstruct color image
  - Compute compression ratio
- Basic Segmentation:
  - Block-wise high-frequency energy features with color overlay output
- Quality Metrics:
  - MSE
  - PSNR
- Desktop GUI (Tkinter):
  - Upload image
  - Choose operation (Smooth / Sharpen / Compress / Segment)
  - View original and processed images
  - Save processed output

## Repository Structure

```text
frequency-domain-image-processing/
|
|-- main.py
|-- gui.py
|-- transforms.py
|-- filters.py
|-- compression.py
|-- segmentation.py
|-- metrics.py
|-- utils.py
|
|-- requirements.txt
|-- README.md
|
|-- sample_images/
|   `-- sample.jpg
|
`-- report/
    `-- project_report.md
```

## Installation

1. Open terminal in `frequency-domain-image-processing`.
2. Create and activate a virtual environment (recommended).
3. Install dependencies:

```bash
pip install -r requirements.txt
```

## How to Run

### Run GUI (recommended)

```bash
python main.py --mode gui
```

### Run Demo Mode

```bash
python main.py --mode demo --image sample_images/sample.jpg
```

Demo mode prints MSE/PSNR/compression stats and opens comparison windows via Matplotlib.

## Folder Explanation

- `main.py`: project entry point (GUI or demo mode).
- `gui.py`: Tkinter user interface logic.
- `transforms.py`: DCT and Haar transforms + inverse transforms.
- `filters.py`: low-pass smoothing and high-pass sharpening in frequency domain.
- `compression.py`: DCT threshold-based compression and reconstruction.
- `segmentation.py`: frequency-feature-based block segmentation.
- `metrics.py`: MSE, PSNR, and compression ratio functions.
- `utils.py`: helper functions for image loading, conversion, and display.
- `sample_images/sample.jpg`: test image bundled with project.
- `report/project_report.md`: complete academic report.

## Quick Test with Sample Image

1. Run:
   - `python main.py --mode gui`
2. The GUI auto-loads `sample_images/sample.jpg` (if present).
3. Select each operation and click `Process`.
4. Observe:
   - Smooth: noise/detail reduction while keeping color.
   - Sharpen: edge/detail enhancement while keeping color.
   - Compress: color reconstruction with quality-size tradeoff.
   - Segment: color overlay highlights high-frequency regions.

## Expected Outputs

- Smoothing reduces high-frequency content and appears softer while preserving color.
- Sharpening enhances edges by boosting high-frequency components in color channels.
- Compression preserves major structures while discarding minor coefficients in color channels.
- Segmentation produces a color overlay that separates detail-rich regions from smoother areas.
- Metrics panel displays quantitative quality indicators (MSE, PSNR) and compression details.
