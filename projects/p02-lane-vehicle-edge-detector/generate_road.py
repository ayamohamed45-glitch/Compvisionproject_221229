import cv2
import numpy as np
import os

# Create the output folder
os.makedirs("images", exist_ok=True)

# Create a blank road scene
height = 540
width = 960

image = np.zeros((height, width, 3), dtype=np.uint8)

# Draw the sky
image[:] = (180, 150, 120)

# Draw the road
road_points = np.array([
    [350, 220],
    [610, 220],
    [950, 540],
    [10, 540]
], dtype=np.int32)

cv2.fillPoly(image, [road_points], (65, 65, 65))

# Draw the left road boundary
cv2.line(image, (350, 220), (10, 540), (255, 255, 255), 8)

# Draw the right road boundary
cv2.line(image, (610, 220), (950, 540), (255, 255, 255), 8)

# Draw dashed yellow lane markings
lane_segments = [
    ((480, 240), (480, 280)),
    ((480, 310), (480, 365)),
    ((480, 400), (480, 470))
]

for start, end in lane_segments:
    cv2.line(image, start, end, (0, 220, 255), 8)

# Save the synthetic road image
cv2.imwrite("images/road.jpg", image)

print("Synthetic road image generated successfully!")