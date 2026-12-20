import cv2
import numpy as np
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

IMAGE_PATH = os.path.join(BASE_DIR, "images", "sample.jpg")
OUTPUT_FOLDER = os.path.join(BASE_DIR, "output")

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# Load the original image
image = cv2.imread(IMAGE_PATH)

if image is None:
    raise FileNotFoundError("Could not load sample.jpg")

# 1. Adjust brightness
brightness = cv2.convertScaleAbs(image, alpha=1, beta=40)

# 2. Adjust contrast
contrast = cv2.convertScaleAbs(image, alpha=1.5, beta=0)

# 3. Convert to grayscale
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# 4. Apply Gaussian blur
blurred = cv2.GaussianBlur(image, (15, 15), 0)

# 5. Apply edge detection
edges = cv2.Canny(gray, 100, 200)

# 6. Apply gamma correction
gamma = 1.5
lookup_table = np.array([
    ((i / 255.0) ** (1 / gamma)) * 255
    for i in range(256)
]).astype("uint8")

gamma_corrected = cv2.LUT(image, lookup_table)

# Save all processed images
cv2.imwrite(os.path.join(OUTPUT_FOLDER, "brightness.jpg"), brightness)
cv2.imwrite(os.path.join(OUTPUT_FOLDER, "contrast.jpg"), contrast)
cv2.imwrite(os.path.join(OUTPUT_FOLDER, "grayscale.jpg"), gray)
cv2.imwrite(os.path.join(OUTPUT_FOLDER, "blurred.jpg"), blurred)
cv2.imwrite(os.path.join(OUTPUT_FOLDER, "edges.jpg"), edges)
cv2.imwrite(os.path.join(OUTPUT_FOLDER, "gamma_corrected.jpg"), gamma_corrected)

print("Image processing completed successfully!")
print("All processed images saved in the output folder.")