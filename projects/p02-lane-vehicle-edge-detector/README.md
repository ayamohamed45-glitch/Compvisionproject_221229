# P02 – Ring-Road Lane & Vehicle-Edge Detector

## 1. Project Overview
A basic Computer Vision project developed using Python and OpenCV to detect road lane boundaries.

## 2. Objectives
- Load a road image.
- Detect road edges.
- Define the road region of interest.
- Detect lane boundaries.
- Display the detected lanes.

## 3. Computer Vision Techniques
- Grayscale Conversion
- Gaussian Blur
- Canny Edge Detection
- Region of Interest (ROI)
- Hough Line Transform
- Line Slope Classification
- Average Lane Line Calculation

## 4. Technologies Used
- Python
- OpenCV
- NumPy

## 5. Dataset
A synthetically generated road image is used for testing.

## 6. Execution

Generate the road image:

python generate_road.py

Run lane detection:

python lane_detection.py

## 7. Results

### Original Road Image
![Original Road](images/road.jpg)

### Detected Edges
![Detected Edges](output/detected_edges.jpg)

### Region of Interest
![Region of Interest](output/roi.jpg)

### Lane Detection
![Lane Detection](output/lane_detection.jpg)

## 8. Project Status
Basic prototype successfully executed using a synthetic road image.

## 9. Limitations
- Tested using a synthetic road image.
- Does not detect vehicles yet.
- Does not process video.
- Real-world road performance has not been evaluated.

## 10. Future Improvements
- Add vehicle detection.
- Process road videos.
- Add temporal smoothing.
- Improve detection under different lighting conditions.

---
**Course:** CSE381 / CSE5635 – Computer Vision