# Frequency Domain Based Image Processing System

## Abstract
This project presents a modular Python system for image processing in the frequency domain. The implementation uses Discrete Cosine Transform (DCT) and Haar transform for analysis and reconstruction, DCT-domain filtering for smoothing and sharpening, coefficient thresholding for compression, and block-frequency features for segmentation. A Tkinter GUI enables interactive experimentation, and objective metrics such as MSE, PSNR, and compression ratio quantify output quality. The system is designed for academic demonstration and practical understanding of frequency-domain image processing.

## Introduction
Spatial-domain methods process pixels directly, while frequency-domain methods process transformed coefficients that represent image energy at different frequencies. Many operations become intuitive in frequency space: low frequencies represent smooth intensity variations, and high frequencies represent edges, textures, and fine detail. This project demonstrates how these principles can be used in a complete, executable software system.

## Theory

### 1. Discrete Cosine Transform (DCT)
The 2D DCT maps an image from spatial coordinates to frequency coefficients. Most image energy concentrates in low-frequency coefficients near the top-left corner of the DCT matrix.

- Forward transform: `cv2.dct()`
- Inverse transform: `cv2.idct()`

### 2. Haar Wavelet Transform
Haar transform decomposes local pixel pairs into average and difference values, providing a simple multi-resolution representation of signal content.

### 3. Frequency Domain Filtering
- Low-pass filtering keeps low-frequency coefficients and suppresses high-frequency components, producing smoothing.
- High-frequency emphasis increases high-frequency contribution to highlight edges and fine structures.

### 4. DCT-Based Compression
Small-magnitude coefficients contribute less visual information. Zeroing them allows compact representation. Reconstructed image quality depends on threshold selection.

### 5. Frequency-Based Segmentation
Blocks with high-frequency energy often correspond to textured or edge-rich regions. Segmenting by block energy percentile provides a simple feature-based segmentation strategy.

### 6. Quality Metrics
- **MSE**: Average squared pixel error.
- **PSNR**: Logarithmic quality score derived from MSE.
- **Compression Ratio**: Original coefficient count divided by retained coefficient count.

## System Architecture

### Module-Level Design
- `main.py`: Entry point (GUI mode or demo mode).
- `gui.py`: User interaction and visualization.
- `transforms.py`: DCT/Haar transforms and inverse functions.
- `filters.py`: Smoothing and sharpening operations.
- `compression.py`: DCT threshold compression pipeline.
- `segmentation.py`: Frequency-feature segmentation.
- `metrics.py`: Quantitative evaluation functions.
- `utils.py`: Shared I/O and helper utilities.

### Data Flow
1. Load input image.
2. Convert to grayscale when required.
3. Apply selected frequency-domain operation.
4. Reconstruct to spatial image.
5. Compute metrics (where applicable).
6. Display and optionally save output.

## Algorithms

### Algorithm A: Low-Pass DCT Smoothing
1. Convert image to grayscale.
2. Compute 2D DCT.
3. Build low-frequency rectangular mask.
4. Multiply DCT coefficients by mask.
5. Apply inverse DCT to reconstruct smoothed image.

### Algorithm B: High-Frequency Sharpening
1. Compute DCT of grayscale image.
2. Derive high-frequency coefficients using inverse low-frequency mask.
3. Add scaled high-frequency terms to original coefficients.
4. Inverse DCT to obtain sharpened image.

### Algorithm C: DCT Threshold Compression
1. Compute DCT coefficients.
2. Apply threshold: set small-magnitude coefficients to zero.
3. Reconstruct image by inverse DCT.
4. Count retained coefficients and compute compression ratio.

### Algorithm D: Frequency-Feature Segmentation
1. Split image into fixed-size blocks.
2. Compute DCT for each block.
3. Ignore lowest-frequency subregion.
4. Compute high-frequency energy of each block.
5. Threshold energy map using percentile.
6. Expand block labels to pixel-level segmentation mask.

## Experimental Results

### Experimental Setup
- Language: Python 3
- Libraries: OpenCV, NumPy, Matplotlib, Tkinter, Pillow
- Input: grayscale or color image (converted as needed)
- Test image: `sample_images/sample.jpg`

### Observed Behavior
- Low-pass filter yields visible smoothing and noise/detail reduction.
- High-frequency emphasis produces stronger edges and textures.
- DCT threshold compression reduces retained coefficients with graceful quality degradation at moderate thresholds.
- Frequency segmentation highlights textured and detail-rich regions.

### Quantitative Indicators
The GUI and demo mode report:
- MSE
- PSNR (dB)
- Compression ratio and retained coefficient percentage (for compression operation)

## Advantages
- Clear educational mapping between theory and executable implementation.
- Modular file structure suitable for extension and unit testing.
- Interactive GUI simplifies experiments for students and demonstrations.
- Uses standard, lightweight scientific Python ecosystem.

## Limitations
- Current implementation primarily uses grayscale processing for core operations.
- Compression ratio metric is coefficient-based (not a full bitstream codec metric).
- Segmentation is basic and block-dependent; results vary with block size and percentile.
- Haar transform is one-level only in this version.

## Future Scope
- Add multilevel wavelet decomposition and reconstruction.
- Support color-space-aware processing (YCrCb, HSV).
- Add adaptive thresholding and quantization matrix-based compression.
- Integrate histogram/edge/frequency hybrid segmentation.
- Add batch mode and automated benchmarking scripts.
- Add unit tests and optional CI workflow.

## Viva Questions (15)
1. What is the difference between spatial-domain and frequency-domain image processing?
2. Why does DCT energy concentrate near low-frequency coefficients for natural images?
3. How does low-pass filtering affect edges?
4. Why does high-frequency emphasis sharpen images?
5. What is the role of `cv2.idct()` in reconstruction?
6. How does threshold choice influence compression quality?
7. Why is PSNR inversely related to MSE?
8. What does an infinite PSNR value indicate?
9. How is compression ratio computed in this project?
10. Why is block size important in frequency-based segmentation?
11. What are the main limitations of block-wise segmentation?
12. How does Haar transform differ conceptually from DCT?
13. Why is grayscale conversion often used before frequency analysis?
14. Which module should be modified to add a new frequency filter?
15. How could this project be extended for real-time video processing?

## Conclusion
The project successfully demonstrates core frequency-domain image processing tasks in a single, executable system. It combines theoretical concepts (DCT/Haar, filtering, compression, segmentation) with practical software architecture, GUI-driven interaction, and quantitative evaluation. The resulting implementation is suitable for academic submissions, classroom demonstrations, and further research-oriented extension.
