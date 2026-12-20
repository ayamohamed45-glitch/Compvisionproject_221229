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


# Extract useful color features from a leaf image
def extract_features(image):

    image = cv2.resize(image, (100, 100))

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    # Green color mask
    lower_green = np.array([25, 40, 20])
    upper_green = np.array([95, 255, 255])

    green_mask = cv2.inRange(hsv, lower_green, upper_green)

    # Brown and dark spot mask
    lower_brown = np.array([0, 40, 20])
    upper_brown = np.array([25, 255, 180])

    brown_mask = cv2.inRange(hsv, lower_brown, upper_brown)

    green_percentage = np.mean(green_mask > 0)
    brown_percentage = np.mean(brown_mask > 0)

    mean_green = np.mean(image[:, :, 1])
    mean_red = np.mean(image[:, :, 2])

    color_variation = np.std(hsv[:, :, 1])

    return [
        green_percentage,
        brown_percentage,
        mean_green,
        mean_red,
        color_variation
    ]


features = []
labels = []

# Load healthy images
for filename in os.listdir(os.path.join(DATA_FOLDER, "healthy")):

    path = os.path.join(DATA_FOLDER, "healthy", filename)
    image = cv2.imread(path)

    if image is not None:
        features.append(extract_features(image))
        labels.append("Healthy")


# Load diseased images
for filename in os.listdir(os.path.join(DATA_FOLDER, "diseased")):

    path = os.path.join(DATA_FOLDER, "diseased", filename)
    image = cv2.imread(path)

    if image is not None:
        features.append(extract_features(image))
        labels.append("Diseased")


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


# Evaluate classifier
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("Crop Leaf Classification Results")
print("--------------------------------")
print("Training images:", len(X_train))
print("Testing images:", len(X_test))
print("Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(
    y_test,
    predictions,
    zero_division=0
))


# Generate confusion matrix
matrix = confusion_matrix(
    y_test,
    predictions,
    labels=["Healthy", "Diseased"]
)

print("Confusion Matrix:")
print(matrix)


# Save confusion matrix visualization
result = np.zeros((350, 400, 3), dtype=np.uint8)

cv2.putText(
    result,
    "Leaf Classification",
    (45, 35),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.8,
    (255, 255, 255),
    2
)

for i in range(2):
    for j in range(2):

        value = int(matrix[i, j])

        x = 70 + j * 150
        y_pos = 100 + i * 110

        cv2.rectangle(
            result,
            (x, y_pos),
            (x + 110, y_pos + 80),
            (80, 150, 80),
            -1
        )

        cv2.putText(
            result,
            str(value),
            (x + 40, y_pos + 52),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (255, 255, 255),
            2
        )

cv2.imwrite(
    os.path.join(OUTPUT_FOLDER, "confusion_matrix.jpg"),
    result
)

print("\nConfusion matrix saved successfully!")