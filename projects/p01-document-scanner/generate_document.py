import cv2
import numpy as np
import os

# Create a blank background
image = np.ones((600, 800, 3), dtype=np.uint8) * 180

# Create a white document
document = np.ones((400, 300, 3), dtype=np.uint8) * 255

# Add a title
cv2.putText(document, "UNIVERSITY REPORT",
            (35, 60), cv2.FONT_HERSHEY_SIMPLEX,
            0.8, (0, 0, 0), 2)

# Add some lines of text
for y in range(120, 350, 40):
    cv2.line(document, (35, y), (260, y), (100, 100, 100), 2)

# Define the document's four corners
source_points = np.float32([
    [0, 0],
    [300, 0],
    [300, 400],
    [0, 400]
])

# Place the document at an angle
destination_points = np.float32([
    [180, 100],
    [550, 150],
    [500, 520],
    [130, 450]
])

# Apply perspective transformation
matrix = cv2.getPerspectiveTransform(
    source_points, destination_points
)

warped_document = cv2.warpPerspective(
    document, matrix, (800, 600)
)

# Save the document image
os.makedirs("images", exist_ok=True)

cv2.imwrite("images/document.jpg", warped_document)

print("Document image created successfully!")