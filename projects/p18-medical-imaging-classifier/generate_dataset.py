import cv2
import numpy as np
import os
import random

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")

CLEAR_DIR = os.path.join(DATASET_DIR, "clear")
OPACITY_DIR = os.path.join(DATASET_DIR, "simulated_opacity")

os.makedirs(CLEAR_DIR, exist_ok=True)
os.makedirs(OPACITY_DIR, exist_ok=True)

random.seed(42)
np.random.seed(42)


def generate_image(has_opacity, index):

    image = np.zeros((200, 200), dtype=np.uint8)

    # Dark X-ray-like background
    image[:] = 25

    # Draw two lung-shaped regions
    cv2.ellipse(
        image, (75, 100), (38, 75),
        0, 0, 360, 65, -1
    )

    cv2.ellipse(
        image, (125, 100), (38, 75),
        0, 0, 360, 65, -1
    )

    # Add simulated tissue texture
    noise = np.random.normal(0, 4, (200, 200))
    image = np.clip(image.astype(float) + noise, 0, 255).astype(np.uint8)

    # Add bright simulated opacity regions
    if has_opacity:

        for _ in range(8):

            x = random.randint(50, 150)
            y = random.randint(55, 150)
            radius = random.randint(5, 12)

            cv2.circle(
                image,
                (x, y),
                radius,
                random.randint(110, 150),
                -1
            )

    # Save image
    if has_opacity:
        path = os.path.join(OPACITY_DIR, f"opacity_{index}.jpg")
    else:
        path = os.path.join(CLEAR_DIR, f"clear_{index}.jpg")

    cv2.imwrite(path, image)


# Generate 30 images in each category
for i in range(30):

    generate_image(False, i)
    generate_image(True, i)

print("Synthetic medical image dataset generated successfully!")
print("Clear images: 30")
print("Simulated opacity images: 30")