import cv2
import numpy as np
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_FOLDER = os.path.join(BASE_DIR, "dataset")

healthy_folder = os.path.join(DATA_FOLDER, "healthy")
diseased_folder = os.path.join(DATA_FOLDER, "diseased")

os.makedirs(healthy_folder, exist_ok=True)
os.makedirs(diseased_folder, exist_ok=True)

# Generate healthy and diseased sample leaves
for i in range(20):

    # Healthy leaf
    healthy = np.zeros((300, 300, 3), dtype=np.uint8)
    healthy[:] = (235, 235, 235)

    cv2.ellipse(
        healthy, (150, 150), (65, 115),
        0, 0, 360, (40, 160, 40), -1
    )

    cv2.line(
        healthy, (150, 50), (150, 250),
        (20, 100, 20), 5
    )

    for y in range(80, 230, 30):
        cv2.line(
            healthy, (150, y), (110, y - 15),
            (20, 110, 20), 2
        )
        cv2.line(
            healthy, (150, y), (190, y - 15),
            (20, 110, 20), 2
        )

    cv2.imwrite(
        os.path.join(healthy_folder, f"healthy_{i}.jpg"),
        healthy
    )

    # Diseased leaf
    diseased = healthy.copy()

    for j in range(12):
        x = np.random.randint(110, 190)
        y = np.random.randint(70, 230)

        cv2.circle(
            diseased, (x, y), 6,
            (20, 30, 100), -1
        )

    cv2.imwrite(
        os.path.join(diseased_folder, f"diseased_{i}.jpg"),
        diseased
    )

print("Sample dataset generated successfully!")
print("Healthy images:", 20)
print("Diseased images:", 20)