# P01 – Automatic Document & ID Scanner

## 1. Project Overview

The Automatic Document & ID Scanner is a basic Computer Vision project developed using Python and OpenCV.

The application takes an image containing a document, detects its boundaries, corrects perspective distortion, and produces a clean, top-down scanned image.

The project demonstrates how traditional image processing techniques can transform a photographed document into a digitally scanned document.

## 2. Project Objectives

- Load an image containing a document.
- Detect the document boundaries.
- Identify the document's four corners.
- Correct perspective distortion.
- Generate a scanned version of the document.
- Save the processed images.

## 3. Computer Vision Techniques

The project uses the following techniques:

1. **Grayscale Conversion:** Converts the input image into grayscale.
2. **Gaussian Blur:** Reduces noise before edge detection.
3. **Canny Edge Detection:** Identifies edges in the image.
4. **Contour Detection:** Finds the document's outer boundary.
5. **Corner Detection:** Estimates the four document corners.
6. **Perspective Transformation:** Converts the document into a top-down view.
7. **Adaptive Thresholding:** Produces a black-and-white scanned version.

## 4. Technologies Used

- Python
- OpenCV
- NumPy

## 5. Dataset

This project uses a synthetically generated document image for testing.

The sample document contains:
- A university report heading.
- Several horizontal text lines.
- Perspective distortion.

The synthetic image allows the scanner to be tested without requiring real personal documents or identification cards.

## 6. Project Structure

```text
p01-document-scanner/
│
├── images/
│   └── document.jpg
│
├── output/
│   ├── comparison.jpg
│   ├── scanned_document.jpg
│   └── scanned_document_bw.jpg
│
├── generate_document.py
├── scan.py
├── requirements.txt
└── README.md
```

## 7. Installation and Execution

Open a terminal inside the `p01-document-scanner` folder.

### Step 1: Install the required libraries

```bash
python -m pip install -r requirements.txt
```

### Step 2: Generate the sample document

```bash
python generate_document.py
```

### Step 3: Run the scanner

```bash
python scan.py
```

The program processes the input image and saves the resulting scanned images inside the `output` folder.

## 8. Results

The scanner successfully processes the generated sample document and produces a corrected top-down image.

### Before and After Comparison

![Document Scanner Comparison](output/comparison.jpg)

### Final Scanned Document

![Scanned Document](output/scanned_document.jpg)

### Black and White Result

![Black and White Scanned Document](output/scanned_document_bw.jpg)

## 9. Project Status

**Completed – Basic Prototype**

The project has been executed successfully using a synthetic document image.

## 10. Limitations

- The current implementation has been tested using a synthetic sample.
- Performance with real photographs has not yet been evaluated.
- Complex backgrounds, poor lighting, and partially hidden document corners may affect detection accuracy.

## 11. Future Improvements

- Test the scanner with different document shapes and orientations.
- Improve corner detection for challenging backgrounds.
- Add support for scanning multiple documents.
- Allow users to select an image through a graphical interface.

---

**Course:** CSE381 / CSE5635 – Computer Vision  
**Project:** P01 – Automatic Document & ID Scanner