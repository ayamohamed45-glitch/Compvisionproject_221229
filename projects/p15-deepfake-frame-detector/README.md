# P15 – Deepfake Frame Detector

## 1. Project Overview

This project demonstrates a basic image classification system that distinguishes between original and manipulated synthetic face-like images.

It uses image processing techniques to extract visual features and a K-Nearest Neighbors (KNN) classifier to classify each image.

## 2. Project Objectives

- Generate a small dataset of original and manipulated images.
- Extract visual features from image frames.
- Train a KNN classification model.
- Evaluate the model using accuracy, precision, recall, and a confusion matrix.

## 3. Dataset

The project uses 60 computer-generated images:

- 30 images labeled Real.
- 30 images labeled Manipulated.

The manipulated images contain artificial red marks added to the generated face-like images.

The dataset is intended for demonstrating image classification and is not a collection of real deepfake images.

## 4. Methodology

The project follows these steps:

1. Generate synthetic face-like images.
2. Load and resize each image.
3. Convert images from BGR to HSV color space.
4. Detect red regions using HSV color thresholds.
5. Calculate the percentage of red pixels.
6. Extract additional features, including brightness and saturation.
7. Train a KNN classifier.
8. Evaluate predictions using a test dataset.

## 5. Technologies Used

- Python
- OpenCV
- NumPy
- Scikit-learn
- K-Nearest Neighbors (KNN)

## 6. Project Structure

```text
p15-deepfake-frame-detector/
│
├── dataset/
│   ├── real/
│   └── manipulated/
│
├── output/
│   └── confusion_matrix.csv
│
├── generate_dataset.py
├── deepfake_detector.py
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
python deepfake_detector.py
```

## 8. Results

The model was evaluated using a test set of 15 images.

| Metric | Result |
|---|---:|
| Training images | 45 |
| Testing images | 15 |
| Accuracy | 100% |

### Confusion Matrix

```text
                 Predicted
              Real  Manipulated

Actual Real     7       0
Actual Manip.   0       8
```

The classifier correctly classified all 15 test images in this experiment.

The result applies only to this small synthetic dataset.

## 9. Limitations

- The dataset contains computer-generated images rather than real deepfake samples.
- The classifier relies on artificial red marks as a manipulation indicator.
- The system does not analyze facial identity, expressions, or video inconsistencies.
- It has not been tested on real deepfake videos.
- The dataset is small and controlled, so the reported accuracy should not be generalized.

## 10. Future Improvements

- Use real and publicly available deepfake datasets.
- Detect and crop faces from video frames.
- Explore CNN-based image classification.
- Analyze multiple video frames and combine predictions using majority voting.
- Evaluate performance on unseen real-world videos.

## 11. Conclusion

This project demonstrates a basic machine-learning approach to classifying synthetic original and manipulated images. It combines image processing, feature extraction, and KNN classification to illustrate the fundamentals of visual manipulation classification.