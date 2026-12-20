# P18 – Medical Imaging Classifier

## 1. Project Overview

This project demonstrates a basic medical-image classification system using image processing and machine learning.

The system classifies computer-generated X-ray-like images into two categories:

- Clear
- Simulated Opacity

A K-Nearest Neighbors (KNN) classifier is used to analyze extracted image features and make predictions.

## 2. Project Objectives

- Generate a small medical-image dataset.
- Apply image preprocessing.
- Extract image intensity features.
- Train a machine-learning classifier.
- Evaluate classification performance.
- Generate a confusion matrix.

## 3. Dataset

The dataset contains 60 computer-generated images:

- 30 Clear images.
- 30 Simulated Opacity images.

The images are generated using Python and OpenCV.

They are educational illustrations and are not real medical X-rays or patient data.

## 4. Methodology

The system follows these steps:

1. Load the generated images.
2. Convert images to grayscale.
3. Resize images to a consistent size.
4. Extract mean intensity and standard deviation.
5. Calculate bright-pixel and dark-pixel percentages.
6. Split the dataset into training and testing sets.
7. Train a KNN classifier.
8. Evaluate predictions using classification metrics and a confusion matrix.

## 5. Technologies Used

- Python
- OpenCV
- NumPy
- Scikit-learn
- K-Nearest Neighbors (KNN)

## 6. Project Structure

```text
p18-medical-imaging-classifier/
│
├── dataset/
│   ├── clear/
│   └── simulated_opacity/
│
├── output/
│   └── confusion_matrix.csv
│
├── generate_dataset.py
├── medical_classifier.py
├── requirements.txt
└── README.md
```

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
python medical_classifier.py
```

The classification results and confusion matrix will be displayed in the terminal.

The confusion matrix is also saved in the output folder.

## 8. Results

The classifier was evaluated using 15 test images.

| Metric | Result |
|---|---:|
| Training images | 45 |
| Testing images | 15 |
| Accuracy | 100% |

### Confusion Matrix

```text
                 Predicted
              Clear  Simulated Opacity

Actual Clear     8          0
Actual Opacity   0          7
```

All 15 test images were correctly classified in this experiment.

These results apply only to the small synthetic dataset.

## 9. Limitations

- The dataset contains generated illustrations rather than real X-ray images.
- The system uses simple image-intensity features.
- The dataset is small and controlled.
- The reported accuracy cannot be generalized to real medical images.
- The classifier is not intended for clinical use or medical diagnosis.

## 10. Future Improvements

- Use real, publicly available medical-image datasets.
- Explore CNN-based image classification.
- Apply transfer learning.
- Improve image preprocessing and feature extraction.
- Evaluate performance on unseen medical images.
- Analyze class imbalance and additional evaluation metrics.

## 11. Conclusion

This project demonstrates the fundamentals of medical-image classification using image processing and machine learning. It combines feature extraction with a KNN classifier to distinguish between two categories of generated X-ray-like images.