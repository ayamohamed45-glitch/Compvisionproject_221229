# P01 - Automatic Document & ID Scanner

## 1. Project Overview
This project is a simple document scanner built using Python and OpenCV.

It takes an image of a document, detects its four corners, corrects the perspective, and creates a clean scanned image.

## 2. Objectives
- Load an image containing a document.
- Detect the document boundaries.
- Find its four corners.
- Correct perspective distortion.
- Save the final scanned image.

## 3. Computer Vision Techniques
- Grayscale conversion
- Gaussian Blur
- Canny Edge Detection
- Contour Detection
- Corner Detection
- Perspective Transformation
- Adaptive Thresholding

## 4. Tools
- Python
- OpenCV
- NumPy
- Matplotlib

## 5. Document Images
The project uses document images for development and testing.

## 6. Expected Output
A corrected, top-down image of the document.

## 7. Project Status
In Development.
## 8. Results

The scanner successfully detects the document boundaries and corrects its perspective.

### Before and After

![Document Scanner Comparison](output/comparison.jpg)

### Scanned Document

![Scanned Document](output/scanned_document.jpg)