# P06 – Sports Court Line Detector

## 1. Project Overview

This project is a basic Computer Vision application developed using Python and OpenCV. It detects straight court markings in a basketball court image using edge detection and line detection techniques.

The system identifies important court boundaries and highlights detected line segments on the original image.

## 2. Project Objectives

- Load a sports court image.
- Identify court markings and boundaries.
- Detect edges using Canny Edge Detection.
- Detect straight lines using the Hough Line Transform.
- Highlight detected lines on the original image.
- Save the processed results.

## 3. Computer Vision Techniques

1. **Grayscale Conversion:** Converts the input image into grayscale.
2. **Gaussian Blur:** Reduces noise before edge detection.
3. **Canny Edge Detection:** Identifies strong edges in the court image.
4. **Hough Line Transform:** Detects straight line segments from the edge image.
5. **Line Visualization:** Draws detected lines over the original court image.

## 4. Technologies Used

- Python
- OpenCV
- NumPy

## 5. Dataset

The project uses a synthetically generated basketball court image containing an outer boundary, center line, center circle, key areas, and basketball hoops.

The generated image provides a controlled environment for demonstrating court-line detection.

## 6. Project Structure

```text
p06-sports-court-line-detector/
│
├── images/
│   └── basketball_court.jpg
│
├── output/
│   ├── court_edges.jpg
│   └── detected_court_lines.jpg
│
├── generate_court.py
├── court_detector.py
├── requirements.txt
└── README.md
```

## 7. Installation and Execution

Install the required libraries:

```bash
python -m pip install -r requirements.txt
```

Generate the basketball court image:

```bash
python generate_court.py
```

Run the line detector:

```bash
python court_detector.py
```

## 8. Results

The program successfully detected 23 line segments in the generated basketball court image.

### Edge Detection

![Court Edge Detection](output/court_edges.jpg)

### Detected Court Lines

![Detected Court Lines](output/detected_court_lines.jpg)

The detected line segments are highlighted in red over the original basketball court image.

## 9. Project Status

**Completed – Basic Prototype**

The system successfully demonstrates edge detection and straight-line detection on a generated basketball court image.

## 10. Limitations

- The project uses a synthetic basketball court image.
- Detection has not been evaluated on real sports court photographs.
- The Hough Line Transform detects straight segments, not complete circular markings.
- Some court lines may appear as multiple overlapping segments.
- Performance may vary with lighting, image quality, and court backgrounds.

## 11. Future Improvements

- Detect circular court markings using Hough Circle Transform.
- Combine line and circle detection.
- Test the system on real sports court photographs.
- Improve line grouping and remove duplicate segments.
- Apply perspective correction to court images.