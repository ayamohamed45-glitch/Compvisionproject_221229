# P14 – Arabic OCR Classifier

## 1. Project Overview

This project demonstrates a basic Arabic character recognition system using image processing and machine learning.

The classifier recognizes five individual Arabic characters:

ا، ب، ت، ث، ج

It uses image preprocessing and a K-Nearest Neighbors (KNN) classifier to identify the characters.

## 2. Objectives

- Understand the fundamentals of Optical Character Recognition (OCR).
- Generate and process Arabic character images.
- Apply grayscale conversion and thresholding.
- Extract pixel-based image features.
- Train a KNN classification model.
- Evaluate character recognition using standard classification metrics.

## 3. Technologies Used

- Python
- OpenCV
- NumPy
- Pillow
- Scikit-learn

## 4. Dataset

A computer-generated dataset was created containing five Arabic character classes.

| Character | Number of Images |
|---|---:|
| ا | 30 |
| ب | 30 |
| ت | 30 |
| ث | 30 |
| ج | 30 |
| **Total** | **150** |

## 5. Methodology

The project follows these steps:

1. Generate Arabic character images using Pillow.
2. Load the images using Pillow to support Arabic folder paths on Windows.
3. Convert images to grayscale.
4. Resize images to 64 × 64 pixels.
5. Apply binary thresholding.
6. Flatten the processed images into feature vectors.
7. Split the dataset into training and testing sets.
8. Train a KNN classifier using three neighbors.
9. Evaluate the predictions.

## 6. Results

The dataset was divided into:

- Training images: 112
- Testing images: 38

**Observed classification accuracy: 71.05%**

### Classification Report

| Character | Precision | Recall | F1-score |
|---|---:|---:|---:|
| ا | 1.00 | 1.00 | 1.00 |
| ب | 0.38 | 0.86 | 0.52 |
| ت | 0.75 | 0.38 | 0.50 |
| ث | 1.00 | 0.38 | 0.55 |
| ج | 1.00 | 1.00 | 1.00 |

### Confusion Matrix

The confusion matrix is saved as:

`output/confusion_matrix.csv`

The results show that the classifier recognizes ا and ج correctly in all test samples, while some confusion occurs between ب، ت، and ث.

## 7. How to Run

Install the required libraries:

```bash
pip install -r requirements.txt
```

Generate the dataset:

```bash
python generate_dataset.py
```

Run the classifier:

```bash
python arabic_ocr.py
```

The classification results and confusion matrix will be displayed in the terminal. The confusion matrix is also saved in the output folder.

## 8. Limitations

- The dataset contains computer-generated character images.
- Only five Arabic characters are included.
- The system recognizes individual characters rather than complete Arabic words or sentences.
- Pixel-based features are sensitive to character position and shape.
- The classifier has not been tested on real handwritten documents or scanned Arabic text.

## 9. Future Improvements

- Include all Arabic alphabet characters.
- Use real handwritten and printed Arabic datasets.
- Improve preprocessing and character segmentation.
- Explore CNN-based character recognition.
- Extend the system to recognize complete Arabic words.

## 10. Conclusion

This project demonstrates a basic Arabic OCR workflow using image preprocessing and KNN classification. The experiment achieved 71.05% accuracy on the generated test dataset and highlighted the difficulty of distinguishing visually similar Arabic characters.