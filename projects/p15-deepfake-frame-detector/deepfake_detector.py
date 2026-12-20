import cv2
import numpy as np
import os

from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_FOLDER = os.path.join(BASE_DIR, "dataset")
OUTPUT_FOLDER = os.path.join(BASE_DIR, "output")

os.makedirs(OUTPUT_FOLDER, exist_ok=True)


def extract_features(image_path):
    image = cv2.imread(image_path)

    if image is None:
        return None

    image = cv2.resize(image, (150, 150))
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    # Detect red areas
    lower_red1 = np.array([0, 80, 80])
    upper_red1 = np.array([10, 255, 255])

    lower_red2 = np.array([170, 80, 80])
    upper_red2 = np.array([180, 255, 255])

    mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
    mask2 = cv2.inRange(hsv, lower_red2, upper_red2)

    red_mask = cv2.bitwise_or(mask1, mask2)

    red_percentage = np.count_nonzero(red_mask) / (150 * 150) * 100

    # Extract additional image features
    brightness = np.mean(hsv[:, :, 2])
    saturation = np.mean(hsv[:, :, 1])

    return [red_percentage, brightness, saturation]


features = []
labels = []

for folder, label in [("real", "Real"), ("manipulated", "Manipulated")]:
    folder_path = os.path.join(DATA_FOLDER, folder)

    for filename in os.listdir(folder_path):
        image_path = os.path.join(folder_path, filename)
        result = extract_features(image_path)

        if result is not None:
            features.append(result)
            labels.append(label)

X = np.array(features)
y = np.array(labels)

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

model = KNeighborsClassifier(n_neighbors=3)
model.fit(X_train, y_train)

predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("Manipulated Frame Classification Results")
print("-----------------------------------------")
print("Training images:", len(X_train))
print("Testing images:", len(X_test))
print("Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(y_test, predictions, zero_division=0))

matrix = confusion_matrix(
    y_test, predictions,
    labels=["Real", "Manipulated"]
)

print("Confusion Matrix:")
print(matrix)

np.savetxt(
    os.path.join(OUTPUT_FOLDER, "confusion_matrix.csv"),
    matrix,
    fmt="%d",
    delimiter=","
)

print("\nResults saved successfully!")