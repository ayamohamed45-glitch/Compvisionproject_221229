import cv2
import numpy as np
import os

# Get the project folder
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Image paths
IMAGE_PATH = os.path.join(BASE_DIR, "images", "egyptian_coins.jpg")
OUTPUT_FOLDER = os.path.join(BASE_DIR, "output")

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# Load the image
image = cv2.imread(IMAGE_PATH)

if image is None:
    print("Error: Could not load the coin image.")
    exit()

# Convert to grayscale
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Reduce noise
blurred = cv2.GaussianBlur(gray, (9, 9), 2)

# Detect circles
circles = cv2.HoughCircles(
    blurred,
    cv2.HOUGH_GRADIENT,
    dp=1.2,
    minDist=80,
    param1=100,
    param2=30,
    minRadius=30,
    maxRadius=75
)

total_value = 0
coin_count = 0

if circles is not None:

    circles = np.uint16(np.around(circles))

    for circle in circles[0]:

        x, y, radius = circle

        # Classify coins based on their radius
        if radius < 43:
            denomination = "25 PT"
            value = 0.25

        elif radius < 57:
            denomination = "50 PT"
            value = 0.50

        else:
            denomination = "1 EGP"
            value = 1.00

        coin_count += 1
        total_value += value

        # Draw the detected circle
        cv2.circle(image, (x, y), radius, (0, 255, 0), 3)

        # Mark the center
        cv2.circle(image, (x, y), 3, (0, 0, 255), -1)

        # Display denomination
        cv2.putText(
            image,
            denomination,
            (x - 40, y - radius - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 0),
            2
        )

# Display results
cv2.putText(
    image,
    f"Coins: {coin_count}",
    (20, 35),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.8,
    (255, 0, 0),
    2
)

cv2.putText(
    image,
    f"Total: {total_value:.2f} EGP",
    (20, 70),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.8,
    (255, 0, 0),
    2
)

# Save result
output_path = os.path.join(OUTPUT_FOLDER, "coin_detection.jpg")
cv2.imwrite(output_path, image)

print("Coin detection completed!")
print("Number of coins:", coin_count)
print("Estimated total value:", total_value, "EGP")
print("Result saved in output/coin_detection.jpg")

# Show result
cv2.imshow("Egyptian Coin Counter", image)
cv2.waitKey(0)
cv2.destroyAllWindows()