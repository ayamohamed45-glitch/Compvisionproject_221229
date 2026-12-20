# P04 – Egyptian Currency Coin Counter & Sorter

## 1. Project Overview

This project is a basic Computer Vision application developed using Python and OpenCV. It detects circular coins in an image, estimates their denominations based on their radius, counts the detected coins, and calculates their estimated total value.

## 2. Project Objectives

- Load an image containing coins.
- Detect circular coins using computer vision techniques.
- Estimate coin sizes.
- Classify coins according to their estimated radius.
- Count the detected coins.
- Calculate the estimated total value.

## 3. Computer Vision Techniques

The project uses the following techniques:

1. **Grayscale Conversion:** Converts the input image into grayscale.
2. **Gaussian Blur:** Reduces image noise before circle detection.
3. **Hough Circle Transform:** Detects circular objects in the image.
4. **Radius Measurement:** Measures the radius of each detected circle.
5. **Radius-Based Classification:** Assigns an illustrative denomination based on the detected radius.

## 4. Technologies Used

- Python
- OpenCV
- NumPy

## 5. Dataset

The project uses a synthetically generated image containing seven Egyptian-style coins in three different sizes.

The radius-to-denomination mapping is illustrative and designed for this demonstration. It has not been calibrated or validated using real Egyptian coins.

## 6. Project Structure

```text
p04-egyptian-coin-counter/
│
├── images/
│   └── egyptian_coins.jpg
│
├── output/
│   └── coin_detection.jpg
│
├── generate_coins.py
├── coin_counter.py
├── requirements.txt
└── README.md
```

## 7. Installation and Execution

Install the required libraries:

```bash
python -m pip install -r requirements.txt
```

Generate the sample coin image:

```bash
python generate_coins.py
```

Run the coin detection program:

```bash
python coin_counter.py
```

## 8. Results

The program successfully detected and classified all seven coins in the generated demonstration image.

**Detection Output:**

![Egyptian Coin Detection Result](output/coin_detection.jpg)

**Observed Results:**

| Measurement | Result |
|---|---:|
| Total detected coins | 7 |
| 1 EGP coins | 3 |
| 50 PT coins | 2 |
| 25 PT coins | 2 |
| Estimated total value | 4.50 EGP |

## 9. Project Status

**Completed – Basic Prototype**

The program successfully demonstrates circle detection, radius measurement, denomination classification, coin counting, and total value calculation on the generated sample image.

## 10. Limitations

- The project uses a synthetic image rather than photographs of real Egyptian coins.
- Denomination classification uses illustrative radius thresholds.
- Overlapping coins may affect detection.
- Performance has not been evaluated under real-world lighting and background conditions.

## 11. Future Improvements

- Test the system using photographs of real Egyptian coins.
- Calibrate coin sizes using a known reference object.
- Improve detection when coins overlap.
- Support different lighting conditions and backgrounds.
- Improve denomination classification.