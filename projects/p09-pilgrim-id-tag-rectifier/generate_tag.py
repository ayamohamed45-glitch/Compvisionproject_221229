import cv2
import numpy as np
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
IMAGE_FOLDER = os.path.join(BASE_DIR, "images")

os.makedirs(IMAGE_FOLDER, exist_ok=True)

# Create background
height, width = 600, 900
image = np.ones((height, width, 3), dtype=np.uint8) * 220

# Create ID tag
tag = np.ones((300, 450, 3), dtype=np.uint8) * 245

# Draw ID border
cv2.rectangle(tag, (10, 10), (440, 290), (30, 30, 30), 4)

# Add updated information
cv2.putText(
    tag, "PILGRIM IDENTIFICATION",
    (35, 60), cv2.FONT_HERSHEY_SIMPLEX,
    0.8, (0, 0, 0), 2
)

cv2.putText(
    tag, "NAME: AYA FAWZY",
    (35, 120), cv2.FONT_HERSHEY_SIMPLEX,
    0.7, (0, 0, 0), 2
)

cv2.putText(
    tag, "GROUP: A",
    (35, 170), cv2.FONT_HERSHEY_SIMPLEX,
    0.7, (0, 0, 0), 2
)

cv2.putText(
    tag, "ID: 221229",
    (35, 220), cv2.FONT_HERSHEY_SIMPLEX,
    0.7, (0, 0, 0), 2
)

# Original ID tag corners
source_points = np.float32([
    [0, 0],
    [449, 0],
    [449, 299],
    [0, 299]
])

# Tilted destination corners
destination_points = np.float32([
    [180, 130],
    [690, 90],
    [720, 440],
    [150, 480]
])

# Apply perspective transformation
matrix = cv2.getPerspectiveTransform(
    source_points,
    destination_points
)

warped_tag = cv2.warpPerspective(
    tag,
    matrix,
    (width, height)
)

# Create mask
mask = cv2.warpPerspective(
    np.ones((300, 450), dtype=np.uint8) * 255,
    matrix,
    (width, height)
)

image[mask > 0] = warped_tag[mask > 0]

# Save image
output_path = os.path.join(
    IMAGE_FOLDER,
    "tilted_id_tag.jpg"
)

cv2.imwrite(output_path, image)

print("Aya's pilgrim ID tag generated successfully!")