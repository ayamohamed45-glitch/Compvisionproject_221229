# P17 – Crowd Density Estimator

## 1. Project Overview

This project demonstrates a basic computer vision system for estimating crowd density in images.

It processes crowd scenes, detects connected regions representing people, classifies crowd density, and generates heatmaps to visualize the scenes.

## 2. Project Objectives

- Generate crowd images with different density levels.
- Separate foreground objects from the background.
- Detect connected components.
- Estimate the number of people.
- Classify crowd density as Low, Medium, or High.
- Generate heatmap visualizations.

## 3. Dataset

The project uses three computer-generated crowd images:

- Low density: 20 generated people.
- Medium density: 60 generated people.
- High density: 120 generated people.

The images are generated using Python and OpenCV.

They are synthetic demonstration images, not real crowd photographs.

## 4. Methodology

The system follows these steps:

1. Load each crowd image.
2. Convert the image to grayscale.
3. Apply binary thresholding to separate foreground regions.
4. Detect connected components.
5. Filter small regions using their area.
6. Estimate the number of people.
7. Classify crowd density.
8. Generate a heatmap using OpenCV.

## 5. Technologies Used

- Python
- OpenCV
- NumPy
- Image Segmentation
- Connected Component Analysis

## 6. Project Structure

```text
p17-crowd-density-estimator/
│
├── images/
│   ├── low_density.jpg
│   ├── medium_density.jpg
│   └── high_density.jpg
│
├── output/
│   ├── low_density_result.jpg
│   ├── low_density_result_heatmap.jpg
│   ├── medium_density_result.jpg
│   ├── medium_density_result_heatmap.jpg
│   ├── high_density_result.jpg
│   └── high_density_result_heatmap.jpg
│
├── generate_crowd.py
├── crowd_detector.py
├── requirements.txt
└── README.md
```

## 7. How to Run

Install the required libraries:

```bash
pip install -r requirements.txt
```

Generate the crowd images:

```bash
python generate_crowd.py
```

Run the crowd detector:

```bash
python crowd_detector.py
```

The annotated images and heatmaps will be saved in the output folder.

## 8. Results

The system successfully processed all three generated scenes.

| Scene | Generated People | Detected Components | Density |
|---|---:|---:|---|
| Low | 20 | 19 | Low |
| Medium | 60 | 53 | Medium |
| High | 120 | 104 | High |

The system correctly classified all three scenes into their intended density categories.

The estimated counts are lower than the generated counts because overlapping figures can be grouped into a single connected component.

## 9. Limitations

- The dataset contains synthetic images.
- Overlapping people may be detected as one component.
- Connected component analysis is sensitive to image thresholding.
- The heatmap visualizes image intensity rather than a calibrated crowd-density measurement.
- The system has not been tested on real crowd photographs.

## 10. Future Improvements

- Use real crowd image datasets.
- Improve segmentation of overlapping people.
- Explore CNN-based crowd counting.
- Generate density maps using more advanced techniques.
- Evaluate counting performance on unseen images.

## 11. Conclusion

This project demonstrates a basic approach to crowd-density estimation using image segmentation and connected component analysis. It estimates the number of people, classifies crowd density, and generates visual heatmaps for different crowd scenes.