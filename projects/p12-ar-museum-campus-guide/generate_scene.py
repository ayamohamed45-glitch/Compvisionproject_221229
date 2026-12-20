import cv2
import numpy as np
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
IMAGE_FOLDER = os.path.join(BASE_DIR, "images")

os.makedirs(IMAGE_FOLDER, exist_ok=True)

# Create a sample museum scene
image = np.zeros((600, 900, 3), dtype=np.uint8)
image[:] = (220, 210, 190)

# Museum wall
cv2.rectangle(image, (50, 50), (850, 500), (190, 190, 190), -1)

# Floor
cv2.rectangle(image, (0, 500), (900, 600), (100, 130, 150), -1)

# Draw a square AR marker on the wall
cv2.rectangle(image, (330, 150), (570, 390), (0, 0, 0), -1)
cv2.rectangle(image, (350, 170), (550, 370), (255, 255, 255), -1)

# Add a simple pattern inside the marker
cv2.rectangle(image, (380, 200), (420, 240), (0, 0, 0), -1)
cv2.rectangle(image, (480, 200), (520, 240), (0, 0, 0), -1)
cv2.rectangle(image, (380, 300), (420, 340), (0, 0, 0), -1)
cv2.rectangle(image, (480, 300), (520, 340), (0, 0, 0), -1)

# Add a label
cv2.putText(
    image, "AR MUSEUM MARKER", (300, 440),
    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2
)

# Save the image
output_path = os.path.join(IMAGE_FOLDER, "museum_scene.jpg")
cv2.imwrite(output_path, image)

print("Museum scene created successfully!")
print("Saved to:", output_path)