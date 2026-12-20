import cv2
import numpy as np
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
VIDEO_PATH = os.path.join(BASE_DIR, "videos", "cairo_traffic.mp4")
OUTPUT_DIR = os.path.join(BASE_DIR, "output")

os.makedirs(OUTPUT_DIR, exist_ok=True)

video = cv2.VideoCapture(VIDEO_PATH)

if not video.isOpened():
    raise ValueError("Could not open traffic video.")

width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = video.get(cv2.CAP_PROP_FPS)

output_path = os.path.join(OUTPUT_DIR, "counted_traffic.mp4")

writer = cv2.VideoWriter(
    output_path,
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (width, height)
)

counting_line = 400
vehicle_count = 0

# Store the previous position of each lane
previous_positions = {}

# Track whether each lane's vehicle has already been counted
counted_lanes = set()

while True:
    success, frame = video.read()

    if not success:
        break

    # Convert frame to HSV
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # Detect orange vehicles
    lower_orange = np.array([10, 100, 100])
    upper_orange = np.array([35, 255, 255])

    mask = cv2.inRange(hsv, lower_orange, upper_orange)

    # Remove small noise
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    for contour in contours:
        area = cv2.contourArea(contour)

        if area < 500:
            continue

        x, y, w, h = cv2.boundingRect(contour)

        center_x = x + w // 2
        center_y = y + h // 2

        # Identify the vehicle lane
        lane = min(
            [122, 272, 402],
            key=lambda value: abs(center_y - value)
        )

        if abs(center_y - lane) > 45:
            continue

        # Draw vehicle rectangle
        cv2.rectangle(
            frame,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2
        )

        # Count each lane's vehicle only once
        if lane in previous_positions and lane not in counted_lanes:

            previous_x = previous_positions[lane]

            if (
                previous_x < counting_line <= center_x
                or previous_x > counting_line >= center_x
            ):
                vehicle_count += 1
                counted_lanes.add(lane)

        previous_positions[lane] = center_x

    # Draw counting line
    cv2.line(
        frame,
        (counting_line, 0),
        (counting_line, height),
        (0, 0, 255),
        2
    )

    cv2.putText(
        frame,
        f"Vehicles Counted: {vehicle_count}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (255, 255, 255),
        2
    )

    writer.write(frame)

video.release()
writer.release()

print("Vehicle counting completed successfully!")
print("Total vehicles counted:", vehicle_count)
print("Saved output to:", output_path)