import cv2
import numpy as np
import os

from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
OUTPUT_DIR = os.path.join(BASE_DIR, "output")

os.makedirs(OUTPUT_DIR, exist_ok=True)


def extract_features(image_path):

    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

    if image is None:
        return None

    image = cv2.resize(image, (100, 100))

    # Extract image intensity features
    mean_intensity = np.mean(image)
    standard_deviation = np.std(image)

    # Calculate bright pixel percentage
    bright_pixels = np.sum(image > 110)
    bright_percentage = bright_pixels / image.size * 100

    # Calculate dark pixel percentage
    dark_pixels = np.sum(image < 50)
    dark_percentage = dark_pixels / image.size * 100

    return [
        mean_intensity,
        standard_deviation,
        bright_percentage,
        dark_percentage
    ]


features = []
labels = []

# Load clear images
for filename in os.listdir(os.path.join(DATASET_DIR, "clear")):

    path = os.path.join(DATASET_DIR, "clear", filename)
    result = extract_features(path)

    if result is not None:
        features.append(result)
        labels.append("Clear")

# Load simulated opacity images
for filename in os.listdir(os.path.join(DATASET_DIR, "simulated_opacity")):

    path = os.path.join(DATASET_DIR, "simulated_opacity", filename)
    result = extract_features(path)

    if result is not None:
        features.append(result)
        labels.append("Simulated Opacity")

X = np.array(features)
y = np.array(labels)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

# Train KNN classifier
model = KNeighborsClassifier(n_neighbors=3)
model.fit(X_train, y_train)

# Make predictions
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("Medical Image Classification Results")
print("-------------------------------------")
print("Training images:", len(X_train))
print("Testing images:", len(X_test))
print("Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(y_test, predictions, zero_division=0))

# Confusion matrix
matrix = confusion_matrix(
    y_test,
    predictions,
    labels=["Clear", "Simulated Opacity"]
)

print("Confusion Matrix:")
print(matrix)

np.savetxt(
    os.path.join(OUTPUT_DIR, "confusion_matrix.csv"),
    matrix,
    fmt="%d",
    delimiter=","
)

print("\nResults saved successfully!")