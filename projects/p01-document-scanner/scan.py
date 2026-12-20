import cv2
import numpy as np
import os


# ----------------------------------
# 1. Set up image paths
# ----------------------------------

image_path = "images/document.jpg"
output_folder = "output"

os.makedirs(output_folder, exist_ok=True)


# ----------------------------------
# 2. Load the document image
# ----------------------------------

image = cv2.imread(image_path)

if image is None:
    print("Error: Could not load the document image.")
    exit()

original = image.copy()


# ----------------------------------
# 3. Convert to grayscale
# ----------------------------------

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


# ----------------------------------
# 4. Apply Gaussian Blur
# ----------------------------------

blur = cv2.GaussianBlur(gray, (5, 5), 0)


# ----------------------------------
# 5. Detect edges using Canny
# ----------------------------------

edges = cv2.Canny(blur, 50, 150)


# ----------------------------------
# 6. Find document contours
# ----------------------------------

contours, _ = cv2.findContours(
    edges,
    cv2.RETR_EXTERNAL,
    cv2.CHAIN_APPROX_SIMPLE
)

contours = sorted(
    contours,
    key=cv2.contourArea,
    reverse=True
)

document_corners = None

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


# ----------------------------------
# 7. Check if document was detected
# ----------------------------------

if document_corners is None:
    print("Error: Could not detect the four document corners.")
    exit()


# ----------------------------------
# 8. Order the four corners
# ----------------------------------

def order_points(points):

    ordered = np.zeros((4, 2), dtype="float32")

    total = points.sum(axis=1)

    ordered[0] = points[np.argmin(total)]  # Top-left
    ordered[2] = points[np.argmax(total)]  # Bottom-right

    difference = np.diff(points, axis=1)

    ordered[1] = points[np.argmin(difference)]  # Top-right
    ordered[3] = points[np.argmax(difference)]  # Bottom-left

    return ordered


corners = order_points(document_corners)


# ----------------------------------
# 9. Calculate output dimensions
# ----------------------------------

top_left, top_right, bottom_right, bottom_left = corners

width_top = np.linalg.norm(top_right - top_left)
width_bottom = np.linalg.norm(bottom_right - bottom_left)

height_left = np.linalg.norm(bottom_left - top_left)
height_right = np.linalg.norm(bottom_right - top_right)

width = int(max(width_top, width_bottom))
height = int(max(height_left, height_right))


# ----------------------------------
# 10. Apply Perspective Transformation
# ----------------------------------

destination_points = np.array([
    [0, 0],
    [width - 1, 0],
    [width - 1, height - 1],
    [0, height - 1]
], dtype="float32")

matrix = cv2.getPerspectiveTransform(
    corners,
    destination_points
)

scanned = cv2.warpPerspective(
    original,
    matrix,
    (width, height)
)


# ----------------------------------
# 11. Convert scanned image to grayscale
# ----------------------------------

scanned_gray = cv2.cvtColor(
    scanned,
    cv2.COLOR_BGR2GRAY
)

scanned_gray = cv2.medianBlur(
    scanned_gray,
    3
)


# ----------------------------------
# 12. Apply Adaptive Thresholding
# ----------------------------------

scanned_bw = cv2.adaptiveThreshold(
    scanned_gray,
    255,
    cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
    cv2.THRESH_BINARY,
    11,
    2
)


# ----------------------------------
# 13. Save scanned images
# ----------------------------------

cv2.imwrite(
    os.path.join(output_folder, "scanned_document.jpg"),
    scanned
)

cv2.imwrite(
    os.path.join(output_folder, "scanned_document_bw.jpg"),
    scanned_bw
)


# ----------------------------------
# 14. Create Before and After Comparison
# ----------------------------------

comparison = cv2.hconcat([
    cv2.resize(original, (400, 500)),
    cv2.resize(scanned, (400, 500))
])

cv2.imwrite(
    os.path.join(output_folder, "comparison.jpg"),
    comparison
)


# ----------------------------------
# 15. Display Results
# ----------------------------------

print("Document scanned successfully!")
print("Scanned color image saved.")
print("Black and white image saved.")
print("Comparison image saved.")

cv2.imshow("Original Image", original)
cv2.imshow("Scanned Document", scanned)
cv2.imshow("Black and White Document", scanned_bw)

cv2.waitKey(0)
cv2.destroyAllWindows()