# P16 – Cairo Vehicle Counter

## 1. Project Overview

This project demonstrates a basic traffic-monitoring system that detects moving vehicles and counts them when they cross a virtual counting line.

A generated Cairo-style traffic video is used to demonstrate vehicle detection and counting using computer vision techniques.

## 2. Project Objectives

- Generate a traffic video containing moving vehicles.
- Detect vehicles using image processing.
- Identify vehicle positions.
- Count vehicles crossing a virtual line.
- Display and save the counting results.

## 3. Dataset

The project uses a computer-generated traffic video containing three moving vehicles.

The video was created using Python and OpenCV.

It is a controlled demonstration dataset, not real Cairo traffic footage.

## 4. Methodology

The system follows these steps:

1. Read the traffic video frame by frame.
2. Convert each frame from BGR to HSV color space.
3. Apply color thresholding to identify orange vehicles.
4. Use morphological operations to remove noise.
5. Detect vehicle contours.
6. Calculate vehicle positions.
7. Identify the vehicle's lane.
8. Count each detected vehicle when it crosses the virtual counting line.

## 5. Technologies Used

- Python
- OpenCV
- NumPy
- Computer Vision
- Image Processing

## 6. Project Structure

```text
p16-cairo-vehicle-counter/
│
├── videos/
│   └── cairo_traffic.mp4
│
├── output/
│   └── counted_traffic.mp4
│
├── generate_traffic.py
├── vehicle_counter.py
├── requirements.txt
└── README.md
```

## 7. How to Run

Install the required libraries:

```bash
pip install -r requirements.txt
```

Generate the traffic video:

```bash
python generate_traffic.py
```

Run the vehicle counter:

```bash
python vehicle_counter.py
```

The processed video will be saved in the output folder.

## 8. Results

The system successfully processed the generated traffic video.

| Metric | Result |
|---|---:|
| Vehicles in generated video | 3 |
| Vehicles counted | 3 |
| Output video | counted_traffic.mp4 |

The final system counted all three generated vehicles in this controlled experiment.

## 9. Limitations

- The project uses synthetic traffic footage.
- Vehicle detection relies on orange color segmentation.
- The system assumes a fixed camera view.
- The lane positions are predefined.
- It has not been tested on real Cairo traffic footage.
- Overlapping vehicles may affect detection and counting.

## 10. Future Improvements

- Test the system using real traffic footage.
- Use object detection models such as YOLO.
- Improve vehicle tracking across frames.
- Support different vehicle colors.
- Detect and classify cars, buses, and motorcycles.
- Add traffic density analysis.

## 11. Conclusion

This project demonstrates how computer vision can be used for basic traffic monitoring. It combines color segmentation, contour detection, and virtual line crossing to count moving vehicles in a generated traffic video.