import cv2
import numpy as np
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

IMAGE_PATH = os.path.join(BASE_DIR, "images", "parking_lot.jpg")
OUTPUT_FOLDER = os.path.join(BASE_DIR, "output")

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# Load parking lot image
image = cv2.imread(IMAGE_PATH)

if image is None:
    print("Error: Could not load parking lot image.")
    exit()

result = image.copy()

# Define parking space coordinates: x, y, width, height
parking_spaces = [
    (80, 100, 180, 200),
    (280, 100, 180, 200),
    (480, 100, 180, 200),
    (680, 100, 180, 200),
    (80, 350, 180, 200),
    (280, 350, 180, 200),
    (480, 350, 180, 200),
    (680, 350, 180, 200)
]

occupied_count = 0
available_count = 0

# Check each parking space
for index, (x, y, w, h) in enumerate(parking_spaces):

    # Extract parking space region
    roi = image[y + 10:y + h - 10, x + 10:x + w - 10]

    # Convert to grayscale
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

    # Calculate average brightness
    brightness = np.mean(gray)

    # Classify space
    if brightness > 90:
        status = "Occupied"
        color = (0, 0, 255)
        occupied_count += 1

    else:
        status = "Available"
        color = (0, 255, 0)
        available_count += 1

    # Draw status rectangle
    cv2.rectangle(
        result,
        (x, y),
        (x + w, y + h),
        color,
        4
    )

    # Display status
    cv2.putText(
        result,
        status,
        (x + 10, y + 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        color,
        2
    )

# Display parking summary
cv2.putText(
    result,
    f"Occupied: {occupied_count}",
    (20, 35),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.8,
    (255, 255, 255),
    2
)

cv2.putText(
    result,
    f"Available: {available_count}",
    (20, 70),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.8,
    (255, 255, 255),
    2
)

# Save output
output_path = os.path.join(
    OUTPUT_FOLDER,
    "parking_detection.jpg"
)

cv2.imwrite(output_path, result)

print("Parking detection completed!")
print("Occupied spaces:", occupied_count)
print("Available spaces:", available_count)
print("Total spaces:", len(parking_spaces))
print("Result saved in output folder.")

# Display result
cv2.imshow("Smart Parking Occupancy Detector", result)
cv2.waitKey(0)
cv2.destroyAllWindows()
