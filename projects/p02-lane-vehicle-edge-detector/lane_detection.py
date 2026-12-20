import cv2
import numpy as np
import os


# ----------------------------------
# 1. Set up image paths
# ----------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

image_path = os.path.join(BASE_DIR, "images", "road.jpg")
output_folder = os.path.join(BASE_DIR, "output")

os.makedirs(output_folder, exist_ok=True)


# ----------------------------------
# 2. Load the road image
# ----------------------------------

image = cv2.imread(image_path)

if image is None:
    print("Error: Could not load road.jpg")
    exit()

result = image.copy()

height, width = image.shape[:2]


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
# 6. Define Region of Interest (ROI)
# ----------------------------------

mask = np.zeros_like(edges)

polygon = np.array([[
    (0, height),
    (int(width * 0.35), int(height * 0.35)),
    (int(width * 0.65), int(height * 0.35)),
    (width, height)
]], dtype=np.int32)

cv2.fillPoly(mask, polygon, 255)

roi = cv2.bitwise_and(edges, mask)


# ----------------------------------
# 7. Detect lines using Hough Transform
# ----------------------------------

lines = cv2.HoughLinesP(
    roi,
    rho=1,
    theta=np.pi / 180,
    threshold=20,
    minLineLength=30,
    maxLineGap=100
)

left_lines = []
right_lines = []


# ----------------------------------
# 8. Separate left and right lines
# ----------------------------------

if lines is not None:

    for line in lines:

        x1, y1, x2, y2 = np.asarray(line).reshape(-1)

        if x2 == x1:
            continue

        slope = (y2 - y1) / (x2 - x1)

        # Ignore horizontal and almost vertical lines
        if abs(slope) < 0.3 or abs(slope) > 5:
            continue

        intercept = y1 - slope * x1

        if slope < 0:
            left_lines.append((slope, intercept))

        else:
            right_lines.append((slope, intercept))


# ----------------------------------
# 9. Calculate average lane lines
# ----------------------------------

def average_lane_line(lines, y_bottom, y_top):

    if len(lines) == 0:
        return None

    average = np.mean(lines, axis=0)

    slope = average[0]
    intercept = average[1]

    x_bottom = int((y_bottom - intercept) / slope)
    x_top = int((y_top - intercept) / slope)

    return (x_bottom, y_bottom, x_top, y_top)


y_bottom = height
y_top = int(height * 0.35)

left_lane = average_lane_line(
    left_lines,
    y_bottom,
    y_top
)

right_lane = average_lane_line(
    right_lines,
    y_bottom,
    y_top
)


# ----------------------------------
# 10. Draw detected lane lines
# ----------------------------------

if left_lane is not None:

    x1, y1, x2, y2 = left_lane

    cv2.line(
        result,
        (x1, y1),
        (x2, y2),
        (0, 255, 0),
        5
    )


if right_lane is not None:

    x1, y1, x2, y2 = right_lane

    cv2.line(
        result,
        (x1, y1),
        (x2, y2),
        (0, 255, 0),
        5
    )


# ----------------------------------
# 11. Save the results
# ----------------------------------

cv2.imwrite(
    os.path.join(output_folder, "detected_edges.jpg"),
    edges
)

cv2.imwrite(
    os.path.join(output_folder, "roi.jpg"),
    roi
)

cv2.imwrite(
    os.path.join(output_folder, "lane_detection.jpg"),
    result
)

print("Lane detection completed!")
print("Results saved inside the output folder.")


# ----------------------------------
# 12. Display the results
# ----------------------------------

cv2.imshow("Original Road", image)
cv2.imshow("Detected Edges", edges)
cv2.imshow("Region of Interest", roi)
cv2.imshow("Lane Detection", result)

cv2.waitKey(0)
cv2.destroyAllWindows()