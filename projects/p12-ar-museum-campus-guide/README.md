# P12 – AR Museum & Campus Guide

## 1. Project Overview

This project demonstrates a basic Augmented Reality (AR) museum guide using Python and OpenCV.

The application detects a square visual marker in a museum scene, estimates its position and orientation, and overlays virtual information and coordinate axes onto the image.

## 2. Objectives

- Understand basic Augmented Reality concepts.
- Detect a square marker using image processing.
- Estimate the marker's pose using `solvePnP`.
- Project virtual 3D axes onto a 2D image.
- Display virtual information on the detected marker.

## 3. Technologies Used

- Python
- OpenCV
- NumPy

## 4. Input Scene

A computer-generated museum scene containing a square visual marker was used.

Input file: `images/museum_scene.jpg`

## 5. Methodology

The project follows these steps:

1. Load the museum scene.
2. Convert the image to grayscale.
3. Apply thresholding to identify the black marker.
4. Detect contours and find the largest square marker.
5. Estimate the marker's pose using `cv2.solvePnP()`.
6. Project three virtual coordinate axes using `cv2.projectPoints()`.
7. Add a museum information label.
8. Save the final AR image.

## 6. Results

The program successfully detected the marker and estimated its pose.

![AR Museum Result](output/ar_result.jpg)

The three colored axes represent the projected coordinate directions:
- Red: X-axis
- Green: Y-axis
- Blue: Z-axis

## 7. How to Run

Install the required libraries:

```bash
pip install -r requirements.txt
```

Generate the sample scene:

```bash
python generate_scene.py
```

Run the AR guide:

```bash
python ar_guide.py
```

The final result will be saved in the `output` folder.

## 8. Limitations

- The project uses a computer-generated scene rather than a live camera feed.
- Camera calibration values are approximate.
- The marker detection method is designed for the specific generated marker.
- The project demonstrates basic pose estimation rather than a complete AR navigation system.

## 9. Future Improvements

- Use a live camera feed.
- Perform real camera calibration.
- Use ArUco markers for more reliable detection.
- Display additional museum information and 3D objects.
- Add navigation between museum exhibits.

## 10. Conclusion

This project demonstrates a basic AR workflow using marker detection, camera pose estimation, and virtual-axis projection. It provides an introduction to combining computer vision with augmented reality applications.