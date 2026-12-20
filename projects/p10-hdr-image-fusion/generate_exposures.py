import cv2
import numpy as np
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
IMAGE_FOLDER = os.path.join(BASE_DIR, "images")

os.makedirs(IMAGE_FOLDER, exist_ok=True)

# Create a sample scene
height, width = 600, 900
image = np.zeros((height, width, 3), dtype=np.uint8)

# Background
image[:] = (100, 150, 190)

# Sky
image[:300, :] = (180, 200, 230)

# Sun
cv2.circle(image, (720, 130), 65, (0, 220, 255), -1)

# Buildings
cv2.rectangle(image, (100, 250), (350, 550), (70, 70, 100), -1)
cv2.rectangle(image, (400, 200), (650, 550), (90, 90, 120), -1)

# Building windows
for x in range(130, 330, 60):
    for y in range(290, 500, 70):
        cv2.rectangle(image, (x, y), (x + 25, y + 35),
                      (200, 200, 150), -1)

# Trees
cv2.circle(image, (780, 400), 85, (20, 120, 30), -1)
cv2.rectangle(image, (765, 400), (795, 570), (40, 60, 30), -1)

# Ground
cv2.rectangle(image, (0, 550), (900, 600), (50, 90, 40), -1)

# Generate different exposure levels
underexposed = cv2.convertScaleAbs(image, alpha=0.4, beta=0)
normal = image.copy()
overexposed = cv2.convertScaleAbs(image, alpha=1.8, beta=20)

# Save images
cv2.imwrite(os.path.join(IMAGE_FOLDER, "underexposed.jpg"), underexposed)
cv2.imwrite(os.path.join(IMAGE_FOLDER, "normal.jpg"), normal)
cv2.imwrite(os.path.join(IMAGE_FOLDER, "overexposed.jpg"), overexposed)

print("Exposure images generated successfully!")
print("Created 3 images with different exposure levels.")