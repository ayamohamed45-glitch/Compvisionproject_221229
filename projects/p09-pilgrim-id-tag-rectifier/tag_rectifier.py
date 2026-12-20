import cv2
import numpy as np
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

IMAGE_PATH = os.path.join(BASE_DIR, "images", "tilted_id_tag.jpg")
OUTPUT_FOLDER = os.path.join(BASE_DIR, "output")

os.makedirs(OUTPUT_FOLDER, exist_ok=True)


def order_points(points):
    ordered = np.zeros((4, 2), dtype="float32")

    total = points.sum(axis=1)
    ordered[0] = points[np.argmin(total)]
    ordered[2] = points[np.argmax(total)]

    difference = np.diff(points, axis=1)
    ordered[1] = points[np.argmin(difference)]
    ordered[3] = points[np.argmax(difference)]

    return ordered


# Load image
image = cv2.imread(IMAGE_PATH)

if image is None:
    print("Error: Could not load ID tag image.")
    exit()

original = image.copy()

# Convert to grayscale
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Blur image
blurred = cv2.GaussianBlur(gray, (5, 5), 0)

# Detect edges
edges = cv2.Canny(blurred, 50, 150)

# Find contours
contours, _ = cv2.findContours(
    edges,
    cv2.RETR_EXTERNAL,
    cv2.CHAIN_APPROX_SIMPLE
)

# Sort contours by area
contours = sorted(
    contours,
    key=cv2.contourArea,
    reverse=True
)

document_corners = None

# Find the four-corner contour
for contour in contours:

    perimeter = cv2.arcLength(contour, True)

    approximation = cv2.approxPolyDP(
        contour,
        0.02 * perimeter,
        True
    )

    if len(approximation) == 4:
        document_corners = approximation.reshape(4, 2)
        break

if document_corners is None:
    print("Error: Could not detect the four ID tag corners.")
    exit()

# Order the corners
rect = order_points(document_corners)

top_left, top_right, bottom_right, bottom_left = rect

# Calculate output width and height
width_a = np.linalg.norm(bottom_right - bottom_left)
width_b = np.linalg.norm(top_right - top_left)

height_a = np.linalg.norm(top_right - bottom_right)
height_b = np.linalg.norm(top_left - bottom_left)

max_width = int(max(width_a, width_b))
max_height = int(max(height_a, height_b))

# Define destination corners
destination = np.array([
    [0, 0],
    [max_width - 1, 0],
    [max_width - 1, max_height - 1],
    [0, max_height - 1]
], dtype="float32")

# Calculate perspective transformation
matrix = cv2.getPerspectiveTransform(
    rect,
    destination
)

# Correct perspective
warped = cv2.warpPerspective(
    original,
    matrix,
    (max_width, max_height)
)

# Apply grayscale and improve contrast
gray_warped = cv2.cvtColor(
    warped,
    cv2.COLOR_BGR2GRAY
)

enhanced = cv2.createCLAHE(
    clipLimit=2.0,
    tileGridSize=(8, 8)
).apply(gray_warped)

# Save results
cv2.imwrite(
    os.path.join(OUTPUT_FOLDER, "detected_edges.jpg"),
    edges
)

cv2.imwrite(
    os.path.join(OUTPUT_FOLDER, "rectified_id_tag.jpg"),
    warped
)

cv2.imwrite(
    os.path.join(OUTPUT_FOLDER, "enhanced_id_tag.jpg"),
    enhanced
)

print("ID tag rectification completed!")
print("Output width:", max_width)
print("Output height:", max_height)
print("Results saved in output folder.")

# Display results
cv2.imshow("Original ID Tag", original)
cv2.imshow("Detected Edges", edges)
cv2.imshow("Rectified ID Tag", warped)
cv2.imshow("Enhanced ID Tag", enhanced)

cv2.waitKey(0)
cv2.destroyAllWindows()