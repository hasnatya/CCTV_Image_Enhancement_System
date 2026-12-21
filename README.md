# CCTV Image Enhancement System

An interactive CCTV image enhancement application built with Python and Streamlit. This project applies digital image processing techniques to improve image quality through noise reduction, contrast enhancement, and image sharpening.

## Overview

CCTV Image Enhancement System is designed to process CCTV video frames and improve their visual quality using various image processing methods. The application provides an interactive interface for selecting processing techniques, configuring parameters, and evaluating image enhancement results.

## Features

- **Video Frame Extraction:** Extracts frames from CCTV videos for image processing.
- **Noise Simulation:** Applies Gaussian and Salt & Pepper noise to simulate image degradation.
- **Noise Reduction:** Implements Median Filtering, Gaussian Filtering, and hybrid filtering combinations.
- **Contrast Enhancement:** Uses Contrast Limited Adaptive Histogram Equalization (CLAHE).
- **Image Sharpening:** Applies Unsharp Masking to enhance image details.
- **Image Quality Evaluation:** Measures processing performance using multiple image quality metrics.
- **Processing History:** Stores project and processing history using SQLite.

## Image Processing Methods

| Method | Description |
|---|---|
| Gaussian Noise | Simulates Gaussian noise in images. |
| Salt & Pepper Noise | Simulates impulse noise in images. |
| Median Filtering | Reduces noise while preserving image edges. |
| Gaussian Filtering | Smooths images to reduce noise. |
| Hybrid Filtering | Combines Gaussian and Median Filtering in different processing sequences. |
| CLAHE | Enhances local image contrast. |
| Unsharp Masking | Sharpens image details and edges. |

## Evaluation Metrics

The application evaluates image processing results using:

- **Mean Squared Error (MSE):** Measures the average squared difference between images.
- **Peak Signal-to-Noise Ratio (PSNR):** Evaluates image reconstruction quality.
- **RMS Contrast:** Measures image contrast based on pixel intensity variation.
- **Shannon Entropy:** Measures the information content of an image.
- **Edge Density:** Measures the proportion of detected edges using Canny edge detection.

## Technologies

- **Programming Language:** Python
- **Image Processing:** OpenCV, NumPy
- **Application Framework:** Streamlit
- **Data Handling:** Pandas
- **Visualization:** Matplotlib
- **Database:** SQLite

## Project Structure

```text
CCTV_Image_Enhancement_System/
├── .streamlit/
│   └── config.toml
├── core/
│   ├── database.py
│   ├── metrics.py
│   └── processing.py
├── data/
│   ├── db/
│   ├── output_frames/
│   └── temp_frames/
├── app.py
├── .gitignore
└── README.md
```

## Installation and Setup

1. Clone the repository:

   ```bash
   git clone https://github.com/hasnatya/CCTV_Image_Enhancement_System.git
   ```

2. Navigate to the project directory:

   ```bash
   cd CCTV_Image_Enhancement_System
   ```

3. Create and activate a virtual environment:

   ```bash
   python -m venv venv
   ```

   Windows:

   ```powershell
   .\venv\Scripts\Activate
   ```

4. Install the required libraries:

   ```bash
   pip install streamlit opencv-python numpy pandas matplotlib
   ```

5. Run the application:

   ```bash
   streamlit run app.py
   ```

6. Open the local URL provided by Streamlit in your browser.

## Project Purpose

This project was developed as an academic project for the Digital Image Processing course to explore image enhancement techniques, compare filtering methods, and evaluate image quality through quantitative metrics.

---

**Developed by:** Hasna Tya Muthya  
**GitHub:** [@hasnatya](https://github.com/hasnatya)