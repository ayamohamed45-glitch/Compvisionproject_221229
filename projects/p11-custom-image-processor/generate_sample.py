import cv2
import numpy as np
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
IMAGE_FOLDER = os.path.join(BASE_DIR, "images")

os.makedirs(IMAGE_FOLDER, exist_ok=True)

# Create a sample colorful image
image = np.zeros((600, 900, 3), dtype=np.uint8)

# Background
image[:] = (180, 210, 230)

# Colored shapes
cv2.rectangle(image, (80, 100), (350, 450), (40, 80, 200), -1)
cv2.circle(image, (550, 270), 140, (40, 180, 70), -1)
cv2.rectangle(image, (700, 350), (850, 500), (200, 100, 30), -1)

# Add text
cv2.putText(image, "IMAGE PROCESSING", (180, 550),
            cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 3)

# Save image
output_path = os.path.join(IMAGE_FOLDER, "sample.jpg")
cv2.imwrite(output_path, image)

print("Sample image created successfully!")
print("Saved to:", output_path)