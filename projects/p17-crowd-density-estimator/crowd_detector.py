import cv2
import numpy as np
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
IMAGE_DIR = os.path.join(BASE_DIR, "images")
OUTPUT_DIR = os.path.join(BASE_DIR, "output")

os.makedirs(OUTPUT_DIR, exist_ok=True)


def detect_crowd(image_path, output_name):

    image = cv2.imread(image_path)

    if image is None:
        print("Could not load:", image_path)
        return

    # Convert image to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Threshold the image to separate people from the background
    _, binary = cv2.threshold(gray, 120, 255, cv2.THRESH_BINARY_INV)

    # Find connected components
    count, labels, stats, centers = cv2.connectedComponentsWithStats(
        binary,
        connectivity=8
    )

    people_count = 0

    for i in range(1, count):

        area = stats[i, cv2.CC_STAT_AREA]

        if area > 80:
            people_count += 1

    # Classify crowd density
    if people_count < 35:
        density = "Low"
    elif people_count < 90:
        density = "Medium"
    else:
        density = "High"

    # Create a heatmap
    heatmap = cv2.applyColorMap(gray, cv2.COLORMAP_JET)

    # Display results
    result = image.copy()

    cv2.putText(
        result,
        f"People Detected: {people_count}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 0, 255),
        2
    )

    cv2.putText(
        result,
        f"Crowd Density: {density}",
        (20, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 0, 255),
        2
    )

    # Save results
    cv2.imwrite(
        os.path.join(OUTPUT_DIR, output_name),
        result
    )

    heatmap_name = output_name.replace(".jpg", "_heatmap.jpg")

    cv2.imwrite(
        os.path.join(OUTPUT_DIR, heatmap_name),
        heatmap
    )

    print("--------------------------------")
    print("Image:", output_name)
    print("People detected:", people_count)
    print("Crowd density:", density)


# Process all three scenes
scenes = [
    "low_density.jpg",
    "medium_density.jpg",
    "high_density.jpg"
]

for scene in scenes:

    image_path = os.path.join(IMAGE_DIR, scene)

    detect_crowd(
        image_path,
        scene.replace(".jpg", "_result.jpg")
    )

print("\nCrowd analysis completed successfully!")