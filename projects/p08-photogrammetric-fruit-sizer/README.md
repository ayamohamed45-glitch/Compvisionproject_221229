# P08 – Photogrammetric Fruit Sizer

## 1. Project Overview

This project is a basic Computer Vision application developed using Python and OpenCV. It detects fruits in an image, measures their diameters in pixels, and converts these measurements into centimeters using a reference object with a known diameter.

## 2. Project Objectives

- Load an image containing multiple fruits.
- Detect fruits using image segmentation.
- Identify fruit boundaries.
- Measure fruit diameters in pixels.
- Calibrate measurements using a reference object.
- Convert pixel measurements into centimeters.
- Display and save the measurement results.

## 3. Computer Vision Techniques

1. **HSV Color Conversion:** Converts the image from BGR to HSV color space.
2. **Color Segmentation:** Separates colorful fruits from the white background.
3. **Morphological Operations:** Reduces small gaps and improves object detection.
4. **Contour Detection:** Identifies the boundaries of individual fruits.
5. **Minimum Enclosing Circle:** Estimates the diameter of each detected fruit.
6. **Reference-Based Calibration:** Uses a known reference diameter to calculate the pixel-to-centimeter ratio.

## 4. Technologies Used

- Python
- OpenCV
- NumPy

## 5. Dataset

The project uses a synthetically generated image containing five colored fruit representations and one reference circle with a known diameter of 5 cm.

The generated image provides a controlled environment for demonstrating object detection and reference-based size measurement.

## 6. Project Structure

```text
p08-photogrammetric-fruit-sizer/
│
├── images/
│   └── fruits.jpg
│
├── output/
│   └── fruit_measurements.jpg
│
├── generate_fruits.py
├── fruit_sizer.py
├── requirements.txt
└── README.md
```

## 7. Installation and Execution

Install the required libraries:

```bash
python -m pip install -r requirements.txt
```

Generate the sample fruit image:

```bash
python generate_fruits.py
```

Run the fruit measurement program:

```bash
python fruit_sizer.py
```

## 8. Results

The program successfully detected five fruits and estimated their diameters using the reference object.

### Fruit Measurement Output

![Fruit Measurement Results](output/fruit_measurements.jpg)

### Observed Measurements

| Fruit | Estimated Diameter |
|---|---:|
| Red fruit | 6.50 cm |
| Green fruit | 5.00 cm |
| Orange fruit | 7.53 cm |
| Yellow fruit | 5.54 cm |
| Dark red fruit | 6.50 cm |

**Total fruits detected: 5**

## 9. Project Status

**Completed – Basic Prototype**

The system successfully demonstrates color-based fruit detection, contour extraction, diameter estimation, and reference-based measurement on a generated image.

## 10. Limitations

- Uses a synthetic image rather than photographs of real fruits.
- Assumes the reference object and fruits are on the same plane.
- Uses color segmentation, which may be affected by lighting and background colors.
- Measurements have not been validated against real physical fruit dimensions.
- Perspective distortion may affect measurement accuracy.

## 11. Future Improvements

- Test the system using photographs of real fruits.
- Improve segmentation under different lighting conditions.
- Use more accurate fruit boundary detection.
- Apply perspective correction.
- Support additional fruit types and shapes.