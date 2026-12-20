import cv2
import numpy as np
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

IMAGE_PATH = os.path.join(BASE_DIR, "images", "basketball_court.jpg")
OUTPUT_FOLDER = os.path.join(BASE_DIR, "output")

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# Load image
image = cv2.imread(IMAGE_PATH)

if image is None:
    print("Error: Could not load basketball court image.")
    exit()

# Grayscale conversion
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Gaussian blur
blurred = cv2.GaussianBlur(gray, (5, 5), 0)

# Canny edge detection
edges = cv2.Canny(blurred, 50, 150)

# Hough Line Transform
lines = cv2.HoughLinesP(
    edges,
    rho=1,
    theta=np.pi / 180,
    threshold=50,
    minLineLength=40,
    maxLineGap=15
)

result = image.copy()
line_count = 0

# Draw detected lines
if lines is not None:

    for line in lines:

        # Normalize line coordinates
        x1, y1, x2, y2 = np.asarray(line).reshape(-1)

        cv2.line(
            result,
            (int(x1), int(y1)),
            (int(x2), int(y2)),
            (0, 0, 255),
            3
        )

        line_count += 1

# Display line count
cv2.putText(
    result,
    f"Detected Lines: {line_count}",
    (20, 35),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.8,
    (255, 0, 0),
    2
)

# Save output images
cv2.imwrite(
    os.path.join(OUTPUT_FOLDER, "court_edges.jpg"),
    edges
)

cv2.imwrite(
    os.path.join(OUTPUT_FOLDER, "detected_court_lines.jpg"),
    result
)

print("Court line detection completed!")
print("Number of detected line segments:", line_count)
print("Results saved in the output folder.")

# Display results
cv2.imshow("Court Edges", edges)
cv2.imshow("Detected Court Lines", result)

cv2.waitKey(0)
cv2.destroyAllWindows()
