import cv2
import numpy as np
import os


# ----------------------------------
# 1. Set up image paths
# ----------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

IMAGE_FOLDER = os.path.join(BASE_DIR, "images")
OUTPUT_FOLDER = os.path.join(BASE_DIR, "output")

os.makedirs(OUTPUT_FOLDER, exist_ok=True)


# ----------------------------------
# 2. Load the three campus images
# ----------------------------------

image1 = cv2.imread(os.path.join(IMAGE_FOLDER, "campus_1.jpg"))
image2 = cv2.imread(os.path.join(IMAGE_FOLDER, "campus_2.jpg"))
image3 = cv2.imread(os.path.join(IMAGE_FOLDER, "campus_3.jpg"))

if image1 is None or image2 is None or image3 is None:
    print("Error: Could not load all campus images.")
    exit()

print("All three images loaded successfully!")


# ----------------------------------
# 3. Create ORB feature detector
# ----------------------------------

orb = cv2.ORB_create(nfeatures=2000)


# ----------------------------------
# 4. Function to stitch two images
# ----------------------------------

def stitch_images(img1, img2):

    gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

    keypoints1, descriptors1 = orb.detectAndCompute(gray1, None)
    keypoints2, descriptors2 = orb.detectAndCompute(gray2, None)

    if descriptors1 is None or descriptors2 is None:
        print("Error: Could not find enough features.")
        return None

    # Match features using Brute Force Matcher
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)

    matches = matcher.knnMatch(
        descriptors2,
        descriptors1,
        k=2
    )

    # Apply ratio test
    good_matches = []

    for pair in matches:

        if len(pair) == 2:

            first, second = pair

            if first.distance < 0.75 * second.distance:
                good_matches.append(first)

    print("Good matches:", len(good_matches))

    if len(good_matches) < 10:
        print("Error: Not enough matching features.")
        return None

    # Extract matching points
    points1 = np.float32([
        keypoints2[m.queryIdx].pt
        for m in good_matches
    ])

    points2 = np.float32([
        keypoints1[m.trainIdx].pt
        for m in good_matches
    ])

    # Calculate Homography using RANSAC
    homography, mask = cv2.findHomography(
        points1,
        points2,
        cv2.RANSAC,
        5.0
    )

    if homography is None:
        print("Error: Could not calculate homography.")
        return None

    # Calculate image boundaries
    h1, w1 = img1.shape[:2]
    h2, w2 = img2.shape[:2]

    corners1 = np.float32([
        [0, 0],
        [0, h2],
        [w2, h2],
        [w2, 0]
    ]).reshape(-1, 1, 2)

    transformed_corners = cv2.perspectiveTransform(
        corners1,
        homography
    )

    corners2 = np.float32([
        [0, 0],
        [0, h1],
        [w1, h1],
        [w1, 0]
    ]).reshape(-1, 1, 2)

    all_corners = np.concatenate(
        (transformed_corners, corners2),
        axis=0
    )

    [xmin, ymin] = np.int32(
        all_corners.min(axis=0).ravel() - 0.5
    )

    [xmax, ymax] = np.int32(
        all_corners.max(axis=0).ravel() + 0.5
    )

    translation = np.array([
        [1, 0, -xmin],
        [0, 1, -ymin],
        [0, 0, 1]
    ])

    # Warp the second image
    panorama = cv2.warpPerspective(
        img2,
        translation @ homography,
        (xmax - xmin, ymax - ymin)
    )

    # Place the first image on the panorama
    panorama[-ymin:h1-ymin, -xmin:w1-xmin] = img1

    return panorama


# ----------------------------------
# 5. Stitch first and second images
# ----------------------------------

print("\nStitching images 1 and 2...")

panorama12 = stitch_images(image1, image2)

if panorama12 is None:
    exit()


# ----------------------------------
# 6. Add the third image
# ----------------------------------

print("\nAdding the third image...")

final_panorama = stitch_images(panorama12, image3)

if final_panorama is None:
    exit()


# ----------------------------------
# 7. Save the final panorama
# ----------------------------------

output_path = os.path.join(
    OUTPUT_FOLDER,
    "campus_panorama.jpg"
)

cv2.imwrite(output_path, final_panorama)

print("\nPanorama created successfully!")
print("Saved at:", output_path)


# ----------------------------------
# 8. Display the result
# ----------------------------------

cv2.imshow("Campus Panorama", final_panorama)

cv2.waitKey(0)
cv2.destroyAllWindows()