import cv2
import numpy as np
import os


# ----------------------------------
# 1. Create output folders
# ----------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
IMAGE_FOLDER = os.path.join(BASE_DIR, "images")

os.makedirs(IMAGE_FOLDER, exist_ok=True)


# ----------------------------------
# 2. Create a large synthetic campus
# ----------------------------------

width = 1300
height = 500

campus = np.zeros((height, width, 3), dtype=np.uint8)

# Sky
campus[:] = (210, 190, 150)

# Ground
cv2.rectangle(
    campus,
    (0, 330),
    (width, height),
    (90, 150, 90),
    -1
)

# Campus building
cv2.rectangle(
    campus,
    (180, 100),
    (950, 330),
    (190, 190, 180),
    -1
)

# Building roof
cv2.rectangle(
    campus,
    (160, 80),
    (970, 110),
    (70, 70, 90),
    -1
)

# Building windows
for x in range(210, 930, 80):
    for y in range(140, 290, 65):

        cv2.rectangle(
            campus,
            (x, y),
            (x + 40, y + 35),
            (100, 150, 190),
            -1
        )

        cv2.rectangle(
            campus,
            (x, y),
            (x + 40, y + 35),
            (50, 50, 50),
            2
        )

# Entrance
cv2.rectangle(
    campus,
    (490, 230),
    (620, 330),
    (90, 90, 110),
    -1
)

# Trees
for x in [80, 1050, 1170]:
    cv2.rectangle(
        campus,
        (x - 8, 270),
        (x + 8, 360),
        (60, 70, 100),
        -1
    )

    cv2.circle(
        campus,
        (x, 245),
        55,
        (40, 120, 40),
        -1
    )

    cv2.circle(
        campus,
        (x - 20, 225),
        25,
        (50, 140, 50),
        -1
    )

# Campus pathway
cv2.fillPoly(
    campus,
    [np.array([
        [450, 330],
        [650, 330],
        [850, 500],
        [250, 500]
    ])],
    (150, 150, 150)
)

# Add details for feature detection
rng = np.random.default_rng(42)

for _ in range(350):
    x = int(rng.integers(0, width))
    y = int(rng.integers(0, height))

    color = tuple(
        int(v) for v in rng.integers(30, 230, 3)
    )

    cv2.circle(
        campus,
        (x, y),
        2,
        color,
        -1
    )


# ----------------------------------
# 3. Create three overlapping images
# ----------------------------------

image_width = 600

starting_positions = [0, 350, 700]

for index, start in enumerate(starting_positions):

    image = campus[
        0:height,
        start:start + image_width
    ]

    filename = os.path.join(
        IMAGE_FOLDER,
        f"campus_{index + 1}.jpg"
    )

    cv2.imwrite(filename, image)

    print(f"Generated: campus_{index + 1}.jpg")


print("\nThree synthetic campus images generated successfully!")