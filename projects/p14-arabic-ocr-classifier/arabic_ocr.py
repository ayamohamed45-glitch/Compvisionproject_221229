import cv2
import numpy as np
import os

from PIL import Image

from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_FOLDER = os.path.join(BASE_DIR, "dataset")
OUTPUT_FOLDER = os.path.join(BASE_DIR, "output")

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

characters = ["ا", "ب", "ت", "ث", "ج"]

features = []
labels = []

# Load Arabic character images using PIL
for character in characters:

    character_folder = os.path.join(DATA_FOLDER, character)

    for filename in os.listdir(character_folder):

        image_path = os.path.join(character_folder, filename)

        try:
            # PIL supports Arabic folder paths on Windows
            image = Image.open(image_path).convert("L")

            image = np.array(image)

            # Resize image
            image = cv2.resize(image, (64, 64))

            # Apply thresholding
            _, image = cv2.threshold(
                image, 127, 255, cv2.THRESH_BINARY_INV
            )

            features.append(image.flatten())
            labels.append(character)

        except Exception as error:
            print("Could not read:", filename, error)

X = np.array(features)
y = np.array(labels)

# Check dataset
if len(X) == 0:
    raise ValueError("No images were loaded. Check the dataset folders.")

print("Total images loaded:", len(X))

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

# Evaluate model
accuracy = accuracy_score(y_test, predictions)

print("\nArabic OCR Classification Results")
print("---------------------------------")
print("Training images:", len(X_train))
print("Testing images:", len(X_test))
print("Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(
    y_test,
    predictions,
    labels=characters,
    zero_division=0
))

# Generate confusion matrix
matrix = confusion_matrix(
    y_test,
    predictions,
    labels=characters
)

print("Confusion Matrix:")
print(matrix)

# Save confusion matrix
np.savetxt(
    os.path.join(OUTPUT_FOLDER, "confusion_matrix.csv"),
    matrix,
    fmt="%d",
    delimiter=","
)

print("\nConfusion matrix saved successfully!")