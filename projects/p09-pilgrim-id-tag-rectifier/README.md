# P09 – Pilgrim ID Tag Rectifier

## 1. Project Overview

This project is a basic Computer Vision application developed using Python and OpenCV. It detects a tilted pilgrim identification tag, identifies its four corners, and corrects its perspective to produce a straight rectangular image.

The system also applies contrast enhancement to improve the readability of the rectified ID.

## 2. Project Objectives

- Load a tilted ID tag image.
- Detect the tag boundaries.
- Identify its four corners.
- Correct perspective distortion.
- Produce a straightened ID image.
- Enhance image contrast and readability.

## 3. Computer Vision Techniques

1. **Grayscale Conversion:** Converts the image into grayscale.
2. **Gaussian Blur:** Reduces noise before edge detection.
3. **Canny Edge Detection:** Identifies the boundaries of the ID tag.
4. **Contour Detection:** Finds object boundaries.
5. **Polygon Approximation:** Identifies the four corners of the tag.
6. **Perspective Transformation:** Uses a homography to straighten the tilted ID.
7. **CLAHE:** Improves local image contrast.

## 4. Technologies Used

- Python
- OpenCV
- NumPy

## 5. Dataset

The project uses a synthetically generated pilgrim identification tag containing:

- Name: AYA FAWZY
- Group: A
- ID: 221229

The tag is placed at an angle to demonstrate perspective correction.

## 6. Project Structure

```text
p09-pilgrim-id-tag-rectifier/
│
├── images/
│   └── tilted_id_tag.jpg
│
├── output/
│   ├── detected_edges.jpg
│   ├── rectified_id_tag.jpg
│   └── enhanced_id_tag.jpg
│
├── generate_tag.py
├── tag_rectifier.py
├── requirements.txt
└── README.md
```

## 7. Installation and Execution

Install the required libraries:

```bash
python -m pip install -r requirements.txt
```

Generate the tilted ID tag:

```bash
python generate_tag.py
```

Run the rectification program:

```bash
python tag_rectifier.py
```

## 8. Results

The program successfully detected the ID tag boundaries and corrected its perspective.

The detected output dimensions were:

- Width: 548 pixels
- Height: 333 pixels

### Edge Detection

![Detected ID Edges](output/detected_edges.jpg)

### Rectified ID Tag

![Rectified ID Tag](output/rectified_id_tag.jpg)

### Enhanced ID Tag

![Enhanced ID Tag](output/enhanced_id_tag.jpg)

## 9. Project Status

**Completed – Basic Prototype**

The system successfully demonstrates contour-based document detection, corner identification, perspective correction, and contrast enhancement.

## 10. Limitations

- Uses a synthetic ID tag image.
- Has not been tested on real pilgrim identification cards.
- Requires the ID boundaries to be sufficiently visible.
- Complex backgrounds and overlapping objects may affect corner detection.
- Does not perform automatic text recognition.

## 11. Future Improvements

- Test the system using real identification cards.
- Add Arabic and English OCR.
- Improve corner detection under different lighting conditions.
- Support multiple ID formats.
- Add automatic image quality assessment.