import cv2
import numpy as np
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
IMAGE_FOLDER = os.path.join(BASE_DIR, "images")

os.makedirs(IMAGE_FOLDER, exist_ok=True)

# Create a white background
image = np.ones((600, 900, 3), dtype=np.uint8) * 255

# Draw synthetic fruits: center, radius, color
fruits = [
    ((180, 250), 65, (0, 0, 255)),      # Apple
    ((400, 250), 50, (0, 180, 0)),      # Lime
    ((620, 250), 75, (0, 140, 255)),   # Orange
    ((180, 450), 55, (0, 180, 255)),   # Peach
    ((400, 450), 65, (0, 0, 200))      # Apple
]

for center, radius, color in fruits:

    cv2.circle(image, center, radius, color, -1)

    # Add a small highlight
    cv2.circle(
        image,
        (center[0] - 15, center[1] - 15),
        12,
        (255, 255, 255),
        -1
    )

# Draw a reference object
# Known reference diameter = 5 cm
reference_center = (730, 450)
reference_radius = 50

cv2.circle(
    image,
    reference_center,
    reference_radius,
    (0, 0, 0),
    3
)

cv2.putText(
    image,
    "Reference: 5 cm",
    (650, 530),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.6,
    (0, 0, 0),
    2
)

# Save image
output_path = os.path.join(
    IMAGE_FOLDER,
    "fruits.jpg"
)

cv2.imwrite(output_path, image)

print("Fruit image generated successfully!")
print("Number of fruits:", len(fruits))
print("Reference diameter: 5 cm")