import cv2
import numpy as np
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
IMAGE_FOLDER = os.path.join(BASE_DIR, "images")

os.makedirs(IMAGE_FOLDER, exist_ok=True)

# Create a green basketball court
height = 600
width = 900

image = np.zeros((height, width, 3), dtype=np.uint8)
image[:] = (70, 130, 65)

# Draw outer court boundary
cv2.rectangle(image, (80, 60), (820, 540), (255, 255, 255), 5)

# Draw center line
cv2.line(image, (450, 60), (450, 540), (255, 255, 255), 4)

# Draw center circle
cv2.circle(image, (450, 300), 75, (255, 255, 255), 4)

# Draw left and right key areas
cv2.rectangle(image, (80, 180), (220, 420), (255, 255, 255), 4)
cv2.rectangle(image, (680, 180), (820, 420), (255, 255, 255), 4)

# Draw free-throw circles
cv2.circle(image, (220, 300), 60, (255, 255, 255), 4)
cv2.circle(image, (680, 300), 60, (255, 255, 255), 4)

# Draw basketball hoops
cv2.circle(image, (100, 300), 12, (0, 140, 255), 3)
cv2.circle(image, (800, 300), 12, (0, 140, 255), 3)

# Save image
output_path = os.path.join(IMAGE_FOLDER, "basketball_court.jpg")
cv2.imwrite(output_path, image)

print("Basketball court image generated successfully!")
