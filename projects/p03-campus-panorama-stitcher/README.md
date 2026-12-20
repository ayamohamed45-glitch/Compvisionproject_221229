# P03 – Landmark & Campus Panorama Stitcher

## 1. Project Overview
A basic Computer Vision project that combines multiple overlapping images into one panoramic image using Python and OpenCV.

## 2. Objectives
- Load multiple overlapping images.
- Detect visual features.
- Match features between images.
- Calculate image transformations.
- Combine images into one panorama.

## 3. Computer Vision Techniques
- Grayscale Conversion
- ORB Feature Detection
- Brute Force Feature Matching
- Lowe's Ratio Test
- RANSAC Homography Estimation
- Perspective Transformation

## 4. Technologies Used
- Python
- OpenCV
- NumPy

## 5. Dataset
Three synthetically generated campus images with overlapping areas.

## 6. Execution

Generate the images:

python generate_campus.py

Run panorama stitching:

python panorama.py

## 7. Results

### Input Images
![Campus Image 1](images/campus_1.jpg)
![Campus Image 2](images/campus_2.jpg)
![Campus Image 3](images/campus_3.jpg)

### Final Panorama
![Campus Panorama](output/campus_panorama.jpg)

## 8. Project Status
Basic panorama stitching prototype successfully executed.

## 9. Limitations
- Tested using synthetic images.
- Slight visible seams may appear between images.
- Real-world photographs have not been evaluated.
- Image alignment may be affected by large perspective changes.

## 10. Future Improvements
- Improve image blending.
- Reduce visible stitching seams.
- Support more input images.
- Test with real campus photographs.

---
**Course:** CSE381 / CSE5635 – Computer Vision