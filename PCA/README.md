# PCA-Based Image Compression Using Principal Component Analysis

## Overview

This project implements image compression using **Principal Component Analysis (PCA)** from scratch using Python and NumPy.

The main objective is to reduce image dimensionality while preserving important visual information. PCA identifies the principal components that capture the maximum variance in image data and uses them to reconstruct the image with fewer dimensions.

Unlike traditional implementations that directly use Scikit-learn's PCA, this project implements the core mathematical operations manually using NumPy.

## Project Objectives

- Understand the mathematical foundations of PCA.
- Implement PCA from scratch using NumPy.
- Apply dimensionality reduction to RGB images.
- Compress and reconstruct images using principal components.
- Determine optimal K using cumulative explained variance.
- Evaluate reconstruction quality using MSE and PSNR.
- Compare compression performance across different K values.

## Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- OpenCV
- Pillow
- Jupyter Notebook

## Project Structure

```text
PCA-Image-Compression/
│
├── data/
│   ├── original.jpg
│   ├── compressed_K10.png
│   ├── compressed_K20.png
│   ├── compressed_K30.png
│   ├── compressed_K50.png
│   ├── compressed_K100.png
│   ├── compressed_K200.png
│   └── compression_results.csv
│
├── 01_data_understanding.ipynb
├── 02_pca_compression.ipynb
├── 03_model_testing.ipynb
│
├── requirements.txt
└── README.md
```

## Methodology

The project follows these steps:

1. **Image Loading:** Load the original RGB image and convert it into NumPy arrays.

2. **Channel Separation:** Separate the image into Red, Green and Blue channels.

3. **Mean Centering:** Calculate the mean of each feature and subtract it from the corresponding pixel values.

4. **Covariance Matrix:** Calculate the covariance matrix to understand relationships between image features.

5. **Eigenvalue and Eigenvector Calculation:** Calculate eigenvalues and eigenvectors using NumPy.

6. **Principal Component Selection:** Sort eigenvalues in descending order and select the top K eigenvectors.

7. **Dimensionality Reduction:** Project the original image data onto the selected principal components.

8. **Image Reconstruction:** Reconstruct the image using the reduced representation and original mean values.

9. **Evaluation:** Compare reconstructed images using explained variance, Mean Squared Error (MSE) and Peak Signal-to-Noise Ratio (PSNR).

## Mathematical Foundation

### 1. Mean Centering

X_centered = X - μ

### 2. Covariance Matrix

C = (X_centeredᵀ × X_centered) / (n - 1)

### 3. Eigenvalue Decomposition

C × v = λ × v

Where:
- λ represents eigenvalues.
- v represents eigenvectors.

### 4. Dimensionality Reduction

X_reduced = X_centered × V_k

### 5. Image Reconstruction

X_reconstructed = X_reduced × V_kᵀ + μ

## Dataset Information

The project uses an RGB portrait image as the input.

| Property | Value |
|---|---|
| Image format | JPEG |
| Width | 402 pixels |
| Height | 468 pixels |
| Color channels | 3 (RGB) |
| Original dimensions | 468 × 402 × 3 |
| Total pixel values | 563,688 |

## Optimal K Selection

The number of principal components is selected using cumulative explained variance.

The project uses a 95% variance-retention threshold.

Experimental results:

| Channel | Optimal K |
|---|---:|
| Red | 27 |
| Green | 24 |
| Blue | 30 |

This allows each color channel to retain at least 95% of its original variance.

## Experimental Results

The following experiments compare different numbers of principal components.

| K | Explained Variance (%) | MSE | PSNR (dB) |
|---:|---:|---:|---:|
| 10 | 87.58 | 482.80 | 21.29 |
| 20 | 93.27 | 261.23 | 23.96 |
| 30 | 95.60 | 170.95 | 25.80 |
| 50 | 97.77 | 86.64 | 28.75 |
| 100 | 99.39 | 23.78 | 34.37 |
| 200 | 99.94 | 2.44 | 44.25 |

### Observations

- Increasing K improves image reconstruction quality.
- Explained variance increases as more principal components are retained.
- MSE decreases with increasing K.
- PSNR increases as reconstruction error decreases.
- Lower K values provide greater dimensionality reduction but introduce more visual distortion.

### Evaluation Metrics

**Mean Squared Error (MSE)**

Measures the average squared difference between original and reconstructed pixel values.

Lower MSE indicates better reconstruction.

**Peak Signal-to-Noise Ratio (PSNR)**

Measures reconstructed image quality in decibels.

Higher PSNR generally indicates better reconstruction quality.

**Explained Variance**

Measures how much of the original data variance is retained by the selected principal components.

**Compression Ratio**

Theoretical dimensionality-reduction ratio based on the number of stored numerical values. This should not be interpreted as actual file-size compression.

## Conclusion

This project demonstrates how Principal Component Analysis can be used for image dimensionality reduction and reconstruction.

The experiments show that a relatively small number of principal components can preserve a substantial amount of image information.

At K = 50, the implementation retains approximately 97.77% explained variance with an MSE of 86.64 and PSNR of 28.75 dB.

The project provides practical experience with PCA mathematics, eigenvalue decomposition, dimensionality reduction, image reconstruction and performance evaluation.

## Installation and Execution

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/PCA-Image-Compression.git
```

Navigate into the project:

```bash
cd PCA-Image-Compression
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Launch Jupyter Notebook:

```bash
jupyter notebook
```

Execute the notebooks in the following order:

1. `01_data_understanding.ipynb`
2. `02_pca_compression.ipynb`
3. `03_model_testing.ipynb`

## Future Improvements

- Implement PCA using Singular Value Decomposition (SVD).
- Experiment with different image datasets.
- Compare RGB channel-wise PCA with grayscale PCA.
- Evaluate actual storage efficiency using different data types.
- Investigate PCA-based image denoising.

## Author

**Saharsh Anand**

Computer Science Engineering Student

---

*This project was developed for educational purposes to understand and implement Principal Component Analysis from scratch.*