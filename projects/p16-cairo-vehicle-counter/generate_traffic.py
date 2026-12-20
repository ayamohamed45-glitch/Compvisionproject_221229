import cv2
import numpy as np
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "videos")

os.makedirs(OUTPUT_DIR, exist_ok=True)

video_path = os.path.join(OUTPUT_DIR, "cairo_traffic.mp4")

width = 800
height = 500

fourcc = cv2.VideoWriter_fourcc(*"mp4v")
video = cv2.VideoWriter(video_path, fourcc, 20, (width, height))

# Create 200 traffic frames
for frame_number in range(200):

    frame = np.zeros((height, width, 3), dtype=np.uint8)

    # Road background
    frame[:] = (80, 80, 80)

    # Road lane markings
    cv2.line(frame, (400, 0), (400, height), (255, 255, 255), 3)

    # Moving vehicles
    car_positions = [
        (100 + frame_number * 3, 100),
        (700 - frame_number * 2, 250),
        (50 + frame_number * 2, 380)
    ]

    for x, y in car_positions:

        x = x % 850

        cv2.rectangle(
            frame,
            (x, y),
            (x + 90, y + 45),
            (0, 180, 255),
            -1
        )

        cv2.rectangle(
            frame,
            (x + 10, y + 5),
            (x + 80, y + 40),
            (255, 255, 255),
            2
        )

    video.write(frame)

video.release()

print("Synthetic Cairo traffic video generated successfully!")
print("Saved to:", video_path)