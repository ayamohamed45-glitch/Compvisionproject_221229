# P07 – Smart Parking Occupancy Detector

## 1. Project Overview

This project is a basic Computer Vision application developed using Python and OpenCV. It analyzes a parking lot image and classifies individual parking spaces as either occupied or available.

The system uses image brightness analysis to distinguish between empty parking spaces and spaces containing vehicles.

## 2. Project Objectives

- Load a parking lot image.
- Define individual parking space regions.
- Analyze each parking space using image processing.
- Classify spaces as occupied or available.
- Count occupied and available spaces.
- Display and save the detection results.

## 3. Computer Vision Techniques

1. **Region of Interest (ROI):** Extracts individual parking spaces for analysis.
2. **Grayscale Conversion:** Converts each parking region into grayscale.
3. **Brightness Analysis:** Calculates average pixel brightness.
4. **Threshold-Based Classification:** Uses a brightness threshold to classify parking spaces.
5. **Result Visualization:** Highlights occupied spaces in red and available spaces in green.

## 4. Technologies Used

- Python
- OpenCV
- NumPy

## 5. Dataset

The project uses a synthetically generated parking lot image containing eight parking spaces.

Four spaces contain simulated vehicles, while the remaining four spaces are empty.

## 6. Project Structure

```text
p07-smart-parking-occupancy/
│
├── images/
│   └── parking_lot.jpg
│
├── output/
│   └── parking_detection.jpg
│
├── generate_parking.py
├── parking_detector.py
├── requirements.txt
└── README.md
```

## 7. Installation and Execution

Install the required libraries:

```bash
python -m pip install -r requirements.txt
```

Generate the parking lot image:

```bash
python generate_parking.py
```

Run the occupancy detector:

```bash
python parking_detector.py
```

## 8. Results

The program successfully classified all eight parking spaces in the generated demonstration image.

### Parking Detection Output

![Parking Detection Result](output/parking_detection.jpg)

### Observed Results

| Measurement | Result |
|---|---:|
| Total parking spaces | 8 |
| Occupied spaces | 4 |
| Available spaces | 4 |

## 9. Project Status

**Completed – Basic Prototype**

The system successfully demonstrates parking space classification and occupancy counting using image processing.

## 10. Limitations

- Uses a synthetic parking lot image.
- Parking space coordinates are predefined.
- Classification relies on average brightness.
- Has not been tested on real parking lot footage.
- Lighting changes and shadows may affect classification.

## 11. Future Improvements

- Use real parking lot camera footage.
- Automatically detect parking space boundaries.
- Improve occupancy classification using background subtraction.
- Support video-based monitoring.
- Add real-time parking availability updates.