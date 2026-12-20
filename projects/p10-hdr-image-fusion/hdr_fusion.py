import cv2
import numpy as np
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
IMAGE_FOLDER = os.path.join(BASE_DIR, "images")
OUTPUT_FOLDER = os.path.join(BASE_DIR, "output")

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# Load the three exposure images
image_paths = [
    os.path.join(IMAGE_FOLDER, "underexposed.jpg"),
    os.path.join(IMAGE_FOLDER, "normal.jpg"),
    os.path.join(IMAGE_FOLDER, "overexposed.jpg")
]

images = []

for path in image_paths:
    image = cv2.imread(path)

    if image is None:
        raise FileNotFoundError(f"Could not load image: {path}")

    images.append(image)

# Combine the exposure images
merge = cv2.createMergeMertens()
fused_image = merge.process(images)

# Convert the result into an 8-bit image
fused_image = np.clip(fused_image * 255, 0, 255).astype(np.uint8)

# Save the final result
output_path = os.path.join(OUTPUT_FOLDER, "hdr_result.jpg")
cv2.imwrite(output_path, fused_image)

print("HDR image fusion completed successfully!")
print("Saved result to:", output_path)

cv2.imshow("HDR Image Fusion Result", fused_image)
cv2.waitKey(0)
cv2.destroyAllWindows()