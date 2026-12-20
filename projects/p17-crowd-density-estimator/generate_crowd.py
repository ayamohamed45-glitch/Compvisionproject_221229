import cv2
import numpy as np
import os
import random

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "images")

os.makedirs(OUTPUT_DIR, exist_ok=True)

random.seed(42)

width = 900
height = 600

# Create three crowd density scenes
scenes = {
    "low_density.jpg": 20,
    "medium_density.jpg": 60,
    "high_density.jpg": 120
}

for filename, person_count in scenes.items():

    image = np.zeros((height, width, 3), dtype=np.uint8)

    # Ground background
    image[:] = (190, 190, 170)

    # Draw a floor grid
    for x in range(0, width, 50):
        cv2.line(image, (x, 0), (x, height), (175, 175, 155), 1)

    for y in range(0, height, 50):
        cv2.line(image, (0, y), (width, y), (175, 175, 155), 1)

    # Generate people
    positions = []

    for _ in range(person_count):

        x = random.randint(25, width - 25)
        y = random.randint(25, height - 25)

        positions.append((x, y))

    for x, y in positions:

        # Body
        cv2.ellipse(
            image,
            (x, y + 12),
            (9, 13),
            0,
            0,
            360,
            (180, 80, 30),
            -1
        )

        # Head
        cv2.circle(
            image,
            (x, y - 5),
            8,
            (0, 140, 255),
            -1
        )

    cv2.imwrite(os.path.join(OUTPUT_DIR, filename), image)

print("Synthetic crowd images generated successfully!")
print("Generated scenes:", len(scenes))