import cv2
import numpy as np
import os
import random

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_FOLDER = os.path.join(BASE_DIR, "dataset")

real_folder = os.path.join(DATA_FOLDER, "real")
fake_folder = os.path.join(DATA_FOLDER, "manipulated")

os.makedirs(real_folder, exist_ok=True)
os.makedirs(fake_folder, exist_ok=True)

# Generate sample face-like images
for i in range(30):

    # Real sample
    real = np.zeros((150, 150, 3), dtype=np.uint8)
    real[:] = (180, 200, 220)

    cv2.circle(real, (75, 75), 50, (180, 150, 120), -1)

    cv2.circle(real, (58, 65), 6, (0, 0, 0), -1)
    cv2.circle(real, (92, 65), 6, (0, 0, 0), -1)

    cv2.ellipse(
        real, (75, 95), (20, 10),
        0, 0, 180, (0, 0, 0), 2
    )

    cv2.imwrite(
        os.path.join(real_folder, f"real_{i}.jpg"),
        real
    )

    # Manipulated sample
    fake = real.copy()

    # Add artificial visual distortions
    for j in range(8):
        x = random.randint(20, 120)
        y = random.randint(20, 120)

        cv2.circle(
            fake, (x, y), 5,
            (0, 0, 255), -1
        )

    cv2.imwrite(
        os.path.join(fake_folder, f"fake_{i}.jpg"),
        fake
    )

print("Synthetic frame dataset generated successfully!")
print("Real images: 30")
print("Manipulated images: 30")