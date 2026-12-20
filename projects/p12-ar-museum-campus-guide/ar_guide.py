import cv2
import numpy as np
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

IMAGE_PATH = os.path.join(BASE_DIR, "images", "museum_scene.jpg")
OUTPUT_FOLDER = os.path.join(BASE_DIR, "output")

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# Load the museum scene
image = cv2.imread(IMAGE_PATH)

if image is None:
    raise FileNotFoundError("Could not load museum_scene.jpg")

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Detect the black square marker
_, threshold = cv2.threshold(
    gray, 80, 255, cv2.THRESH_BINARY_INV
)

contours, _ = cv2.findContours(
    threshold, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
)

marker_corners = None
largest_area = 0

# Find the largest square contour
for contour in contours:
    area = cv2.contourArea(contour)

    if area < 1000:
        continue

    perimeter = cv2.arcLength(contour, True)
    approx = cv2.approxPolyDP(
        contour, 0.02 * perimeter, True
    )

    if len(approx) == 4 and area > largest_area:
        marker_corners = approx.reshape(4, 2).astype(np.float32)
        largest_area = area

if marker_corners is None:
    raise ValueError("No square marker detected.")

# Order the four corners
def order_points(points):
    ordered = np.zeros((4, 2), dtype=np.float32)

    total = points.sum(axis=1)
    difference = np.diff(points, axis=1)

    ordered[0] = points[np.argmin(total)]       # Top-left
    ordered[2] = points[np.argmax(total)]       # Bottom-right
    ordered[1] = points[np.argmin(difference)]  # Top-right
    ordered[3] = points[np.argmax(difference)]  # Bottom-left

    return ordered

image_points = order_points(marker_corners)

# Define the marker's real-world square coordinates (6 cm)
object_points = np.array([
    [0, 0, 0],
    [6, 0, 0],
    [6, 6, 0],
    [0, 6, 0]
], dtype=np.float32)

# Approximate camera calibration values
height, width = image.shape[:2]

camera_matrix = np.array([
    [900, 0, width / 2],
    [0, 900, height / 2],
    [0, 0, 1]
], dtype=np.float32)

distortion = np.zeros((5, 1), dtype=np.float32)

# Estimate the camera position and orientation
success, rotation_vector, translation_vector = cv2.solvePnP(
    object_points,
    image_points,
    camera_matrix,
    distortion
)

if not success:
    raise RuntimeError("Could not estimate marker pose.")

# Define the three AR axes
axis_points = np.float32([
    [3, 3, 0],
    [5, 3, 0],
    [3, 5, 0],
    [3, 3, -2]
])

# Project the axes onto the image
projected_points, _ = cv2.projectPoints(
    axis_points,
    rotation_vector,
    translation_vector,
    camera_matrix,
    distortion
)

projected_points = projected_points.reshape(-1, 2).astype(int)

origin = tuple(projected_points[0])

# Draw the axes
cv2.line(image, origin, tuple(projected_points[1]), (0, 0, 255), 5)
cv2.line(image, origin, tuple(projected_points[2]), (0, 255, 0), 5)
cv2.line(image, origin, tuple(projected_points[3]), (255, 0, 0), 5)

# Add a virtual information label
cv2.putText(
    image,
    "Museum Information",
    (int(image_points[0][0]), int(image_points[0][1]) - 20),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.7,
    (0, 0, 255),
    2
)
# Save the AR result
output_path = os.path.join(OUTPUT_FOLDER, "ar_result.jpg")
cv2.imwrite(output_path, image)

print("AR guide completed successfully!")
print("Marker detected and pose estimated.")
print("Saved result to:", output_path)

cv2.imshow("AR Museum Guide", image)
cv2.waitKey(0)
cv2.destroyAllWindows()
