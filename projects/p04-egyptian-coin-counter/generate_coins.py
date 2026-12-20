import cv2
import numpy as np
import os

# ----------------------------------
# 1. Create image folder
# ----------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
IMAGE_FOLDER = os.path.join(BASE_DIR, "images")

os.makedirs(IMAGE_FOLDER, exist_ok=True)

# ----------------------------------
# 2. Create background
# ----------------------------------

height = 600
width = 900

image = np.zeros((height, width, 3), dtype=np.uint8)
image[:] = (225, 220, 205)

# ----------------------------------
# 3. Define synthetic coins
# ----------------------------------

coins = [
    (160, 160, 65, "1 EGP"),
    (360, 160, 48, "50 PT"),
    (560, 160, 38, "25 PT"),
    (760, 160, 65, "1 EGP"),
    (250, 400, 48, "50 PT"),
    (480, 400, 38, "25 PT"),
    (700, 400, 65, "1 EGP")
]

# ----------------------------------
# 4. Draw coins
# ----------------------------------

for x, y, radius, label in coins:

    # Outer coin
    cv2.circle(
        image,
        (x, y),
        radius,
        (100, 150, 180),
        -1
    )

    # Inner circle
    cv2.circle(
        image,
        (x, y),
        int(radius * 0.8),
        (180, 190, 200),
        3
    )

    # Coin center
    cv2.circle(
        image,
        (x, y),
        int(radius * 0.25),
        (120, 140, 160),
        -1
    )

    # Label
    cv2.putText(
        image,
        label,
        (x - radius, y + radius + 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (30, 30, 30),
        2
    )

# ----------------------------------
# 5. Save image
# ----------------------------------

output_path = os.path.join(
    IMAGE_FOLDER,
    "egyptian_coins.jpg"
)

cv2.imwrite(output_path, image)

print("Coin image generated successfully!")