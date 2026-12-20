import cv2
import numpy as np
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

IMAGE_PATH = os.path.join(BASE_DIR, "images", "fruits.jpg")
OUTPUT_FOLDER = os.path.join(BASE_DIR, "output")

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# Known reference diameter
REFERENCE_DIAMETER_CM = 5.0
REFERENCE_DIAMETER_PIXELS = 100

# Calculate pixel-to-centimeter ratio
pixels_per_cm = REFERENCE_DIAMETER_PIXELS / REFERENCE_DIAMETER_CM

# Load image
image = cv2.imread(IMAGE_PATH)

if image is None:
    print("Error: Could not load fruit image.")
    exit()

result = image.copy()

# Convert image to HSV
hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

# Detect colorful objects
lower_color = np.array([0, 80, 50])
upper_color = np.array([179, 255, 255])

mask = cv2.inRange(hsv, lower_color, upper_color)

# Remove small noise
kernel = np.ones((5, 5), np.uint8)
mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

# Find fruit contours
contours, _ = cv2.findContours(
    mask,
    cv2.RETR_EXTERNAL,
    cv2.CHAIN_APPROX_SIMPLE
)

fruit_count = 0

print("Pixels per centimeter:", pixels_per_cm)

# Process each fruit
for contour in contours:

    area = cv2.contourArea(contour)

    if area < 3000:
        continue

    # Find enclosing circle
    (x, y), radius = cv2.minEnclosingCircle(contour)

    diameter_pixels = radius * 2
    diameter_cm = diameter_pixels / pixels_per_cm

    fruit_count += 1

    # Draw fruit boundary
    cv2.circle(
        result,
        (int(x), int(y)),
        int(radius),
        (0, 255, 0),
        3
    )

    # Display measurement
    cv2.putText(
        result,
        f"{diameter_cm:.2f} cm",
        (int(x) - 45, int(y) - int(radius) - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 0, 0),
        2
    )

    print(
        f"Fruit {fruit_count}: "
        f"{diameter_pixels:.1f} pixels = "
        f"{diameter_cm:.2f} cm"
    )

# Display total fruit count
cv2.putText(
    result,
    f"Total Fruits: {fruit_count}",
    (20, 40),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.9,
    (0, 0, 0),
    2
)

# Save result
output_path = os.path.join(
    OUTPUT_FOLDER,
    "fruit_measurements.jpg"
)

cv2.imwrite(output_path, result)

print("\nFruit measurement completed!")
print("Total fruits detected:", fruit_count)
print("Result saved in output folder.")

# Display results
cv2.imshow("Fruit Measurements", result)
cv2.waitKey(0)
cv2.destroyAllWindows()