# P13 – Crop Leaf Disease Classifier

## 1. Project Overview

This project demonstrates a basic crop leaf classification system using image processing and machine learning.

The classifier identifies two categories:

- Healthy leaves
- Diseased leaves

The project uses color-based feature extraction and a K-Nearest Neighbors (KNN) classifier.

## 2. Objectives

- Understand basic image classification.
- Extract useful color features from leaf images.
- Identify green and brown regions.
- Train a KNN classification model.
- Evaluate the model using accuracy, precision, recall, and a confusion matrix.

## 3. Technologies Used

- Python
- OpenCV
- NumPy
- Scikit-learn

## 4. Dataset

The project uses a computer-generated dataset containing:

| Category | Number of Images |
|---|---:|
| Healthy | 20 |
| Diseased | 20 |
| Total | 40 |

The diseased samples contain artificially generated brown spots.

## 5. Methodology

The project follows these steps:

1. Generate healthy and diseased leaf images.
2. Load the images using OpenCV.
3. Resize the images.
4. Convert images from BGR to HSV color space.
5. Extract green percentage, brown percentage, mean color values, and color variation.
6. Split the dataset into training and testing sets.
7. Train a KNN classifier with three neighbors.
8. Evaluate the predictions.

## 6. Results

The dataset was divided into:

- Training images: 30
- Testing images: 10

**Observed accuracy: 100%**

### Confusion Matrix

![Confusion Matrix](output/confusion_matrix.jpg)

All 10 test images were classified correctly in this experiment.

**Note:** This result applies only to the small synthetic dataset. It should not be interpreted as real-world crop disease detection accuracy.

## 7. How to Run

Install the required libraries:

```bash
pip install -r requirements.txt
```

Generate the dataset:

```bash
python generate_dataset.py
```

Train and evaluate the classifier:

```bash
python leaf_classifier.py
```

The confusion matrix will be saved in the `output` folder.

## 8. Limitations

- The dataset contains computer-generated images.
- Only two classes are included.
- The dataset is small and visually controlled.
- The classifier has not been tested on real crop photographs.
- The model cannot identify specific plant diseases.

## 9. Future Improvements

- Use real agricultural leaf datasets.
- Include multiple disease categories.
- Compare KNN with other machine-learning algorithms.
- Explore CNN-based classification.
- Test the system under different lighting conditions.

## 10. Conclusion

This project demonstrates a basic machine-learning workflow for crop leaf classification. It combines color-based feature extraction with KNN and evaluates the results using standard classification metrics.