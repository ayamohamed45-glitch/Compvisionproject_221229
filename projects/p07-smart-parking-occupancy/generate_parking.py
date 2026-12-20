import cv2
import numpy as np
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
IMAGE_FOLDER = os.path.join(BASE_DIR, "images")

os.makedirs(IMAGE_FOLDER, exist_ok=True)

# Create parking lot background
height = 600
width = 1000

image = np.zeros((height, width, 3), dtype=np.uint8)
image[:] = (65, 65, 65)

# Draw parking spaces
parking_spaces = [
    (80, 100, 180, 200),
    (280, 100, 180, 200),
    (480, 100, 180, 200),
    (680, 100, 180, 200),
    (80, 350, 180, 200),
    (280, 350, 180, 200),
    (480, 350, 180, 200),
    (680, 350, 180, 200)
]

# Select occupied parking spaces
occupied_spaces = [0, 2, 4, 7]

for i, (x, y, w, h) in enumerate(parking_spaces):

    # Draw parking-space boundaries
    cv2.rectangle(
        image,
        (x, y),
        (x + w, y + h),
        (255, 255, 255),
        3
    )

    # Add a synthetic car to occupied spaces
    if i in occupied_spaces:

        cv2.rectangle(
            image,
            (x + 35, y + 35),
            (x + w - 35, y + h - 35),
            (30, 120, 200),
            -1
        )

        cv2.rectangle(
            image,
            (x + 55, y + 55),
            (x + w - 55, y + h - 55),
            (100, 160, 210),
            -1
        )

# Save image
output_path = os.path.join(
    IMAGE_FOLDER,
    "parking_lot.jpg"
)

cv2.imwrite(output_path, image)

print("Synthetic parking lot generated successfully!")
print("Total parking spaces:", len(parking_spaces))
print("Occupied spaces:", len(occupied_spaces))
print("Available spaces:", len(parking_spaces) - len(occupied_spaces))
